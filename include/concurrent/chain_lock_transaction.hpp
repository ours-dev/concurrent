/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
#ifndef CONCURRENT_CHAIN_LOCK_TRANSACTION_HPP
#define CONCURRENT_CHAIN_LOCK_TRANSACTION_HPP 1

#include <concurrent/chain_lock.hpp>

#include <concepts>
#include <type_traits>
#include <utility>

#include <ustl/option.hpp>

namespace concurrent {
/// One operation on several chain locks: the token it takes them under, how many it holds, and the
/// loop that starts it over after a back-off.
///
/// The environment derives from it and supplies:
///   - `static auto active() -> Derived *` and `static auto set_active(Derived *)`: the slot of the
///     CPU the caller runs on.
///   - `template <typename Tag> struct StateSaver`: saves what |Tag| names when constructed and
///     restores it when destroyed; `relax()` restores it, waits once and saves it again.
///   - `struct Relax`: one turn of a spin loop.
template <typename Derived>
class ChainLockTransaction {
    using Self = ChainLockTransaction;

  public:
    /// What an attempt asks for instead of returning a value.
    enum class Action {
        /// Start over under the same token.
        Backoff,
    };

    /// The value of an attempt that has nothing to return.
    struct Done {};

    /// What one attempt comes to: a value, or an Action.
    template <typename T = Done>
    class [[nodiscard]] Result {
      public:
        using Value = T;

        Result(Action) {}

        template <typename U>
            requires(std::constructible_from<T, U &&> &&
                     !std::same_as<std::remove_cvref_t<U>, Result>)
        Result(U &&value) : m_value(T(std::forward<U>(value))) {}

        [[nodiscard]]
        auto is_backoff() const -> bool {
            return m_value.is_none();
        }

        [[nodiscard]]
        auto take() && -> T {
            return *std::move(m_value);
        }

      private:
        ustl::Option<T> m_value;
    };

    /// What a thread keeps on its stack while another has its CPU: its transaction, and the token
    /// the reserved one stands in for. Empty is what a thread that has never saved one restores.
    struct SavedState {
        Derived *transaction{};
        ChainLockToken token{};
    };

    /// Before a context switch: the active transaction goes on under the reserved token number
    /// |index|, which every drawn token gives way to.
    ///
    /// Behavior: the transaction stays the active one, and the caller puts its token in the locks it
    /// keeps across the switch.
    ///
    /// Returns:
    ///   - what restore() takes back.
    ///
    /// Pre:
    ///   - a transaction is active and not saved already.
    ///   - no other CPU uses |index|.
    [[nodiscard]]
    static auto save_and_use_reserved_token(u64 index) -> SavedState {
        auto &transaction = active_ref();
        auto const token = transaction.m_token;
        detail::require(!token.is_reserved());
        transaction.m_token = ChainLockToken::reserved(index);
        return SavedState{&transaction, token};
    }

    /// After a context switch, on the thread switched to: the CPU's slot takes what that thread
    /// saved, in place of whatever the thread before it left there.
    ///
    /// Behavior: |saved|'s transaction is the active one again, under its own token; with an empty
    /// |saved| none is.
    ///
    /// Pre:
    ///   - |saved| is what the running thread saved, or empty.
    static auto restore(SavedState const &saved) -> void {
        if (saved.transaction != nullptr) {
            saved.transaction->m_token = saved.token;
        }
        Derived::set_active(saved.transaction);
    }

    /// Runs |attempt| under one transaction until it returns a value.
    ///
    /// Behavior: |attempt| returns a Result and is run again, under the same token, each time it
    /// returns Action::Backoff. What |Tag| names is saved around each run and restored between two.
    ///
    /// Returns:
    ///   - the value of the attempt that did not back off, or nothing for Result<>.
    ///
    /// Pre:
    ///   - no transaction is active on the CPU.
    ///   - an attempt that backs off has written nothing the chain locks protect.
    ///
    /// Post:
    ///   - no transaction is active and no chain lock of this one is held.
    template <typename Tag, typename Attempt>
    static auto until_done(Tag, Attempt &&attempt) {
        typename Derived::template StateSaver<Tag> saver;
        return until_done_under(saver, attempt);
    }

    /// until_done() under state that the caller has saved, for one whose next step needs it saved.
    ///
    /// Behavior: |saver|'s relax() restores the state between two attempts and saves it again.
    ///
    /// Returns:
    ///   - as until_done().
    ///
    /// Pre:
    ///   - as until_done(), and |saver| holds the state saved.
    ///
    /// Post:
    ///   - as until_done(), and the state is still saved: |saver| restores it.
    template <typename Saver, typename Attempt>
    static auto until_done_under(Saver &saver, Attempt &&attempt) {
        using Outcome = std::invoke_result_t<Attempt &>;

        // Ends before the caller's state is restored: it is the active one only under it.
        Derived transaction;

        while (true) {
            Outcome outcome = attempt();
            if (!outcome.is_backoff()) {
                if constexpr (std::same_as<typename Outcome::Value, Done>) {
                    return;
                } else {
                    return std::move(outcome).take();
                }
            }

            // A lock kept across the wait is one an older walk can wait for while this one waits
            // for it, and after finalize() there may be writes a second run cannot undo.
            detail::require(transaction.m_num_locks_held == 0 && !transaction.m_finalized);

            // Not the active one while waiting: the saved state is back, so the CPU may run other
            // work that begins a transaction of its own.
            transaction.deactivate();
            saver.relax();
            transaction.activate();
        }
    }

    /// The transaction of the CPU the caller runs on.
    ///
    /// Pre:
    ///   - one is active.
    static auto active_ref() -> Derived & {
        auto *const transaction = Derived::active();
        detail::require(transaction != nullptr);
        return *transaction;
    }

    /// Declares the set of locks complete: the writes may start, and nothing more is acquired.
    ///
    /// Pre:
    ///   - a transaction is active and not finalized.
    static auto finalize() -> void {
        auto &transaction = active_ref();
        detail::require(!transaction.m_finalized);
        transaction.m_finalized = true;
    }

    /// Lets the active transaction acquire again, under the same token.
    ///
    /// Pre:
    ///   - it is finalized and holds at most one chain lock.
    static auto restart() -> void {
        auto &transaction = active_ref();
        detail::require(transaction.m_finalized && transaction.m_num_locks_held <= 1);
        transaction.m_finalized = false;
    }

    [[nodiscard]]
    auto token() const -> ChainLockToken {
        return m_token;
    }

    [[nodiscard]]
    auto num_locks_held() const -> u32 {
        return m_num_locks_held;
    }

    [[nodiscard]]
    auto is_finalized() const -> bool {
        return m_finalized;
    }

    /// Counts a chain lock taken under token().
    ///
    /// Pre:
    ///   - the transaction is not finalized.
    auto note_acquired() -> void {
        detail::require(!m_finalized);
        ++m_num_locks_held;
    }

    /// Counts a chain lock of this transaction released.
    auto note_released() -> void {
        detail::require(m_num_locks_held > 0);
        --m_num_locks_held;
    }

    ChainLockTransaction(Self const &) = delete;
    auto operator=(Self const &) -> Self & = delete;

  protected:
    ChainLockTransaction() : m_token(ChainLockTokenGenerator::next()) {
        activate();
    }

    ~ChainLockTransaction() {
        // A lock left behind keeps a token nobody will release: every later walk that meets it
        // spins or backs off for good.
        detail::require(m_num_locks_held == 0);
        deactivate();
    }

  private:
    auto activate() -> void {
        // Two tokens on one CPU: the inner walk is the younger, and backing off it would leave the
        // outer one's locks held by a CPU that waits.
        detail::require(Derived::active() == nullptr);
        Derived::set_active(static_cast<Derived *>(this));
    }

    auto deactivate() -> void {
        detail::require(Derived::active() == static_cast<Derived *>(this));
        Derived::set_active(nullptr);
    }

    ChainLockToken m_token;
    u32 m_num_locks_held{0};
    bool m_finalized{false};
};

} // namespace concurrent

#endif // #ifndef CONCURRENT_CHAIN_LOCK_TRANSACTION_HPP
