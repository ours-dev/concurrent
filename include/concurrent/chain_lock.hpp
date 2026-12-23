/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
#ifndef CONCURRENT_CHAIN_LOCK_HPP
#define CONCURRENT_CHAIN_LOCK_HPP 1

#include <ours/assert.hpp>
#include <ours/compiler.hpp>

#include <atomic>

namespace concurrent {
/// # Chain locks
///
/// A chain lock is a spin lock for object graphs whose shape is discovered
/// while walking them, so neither the set of locks an operation needs nor the
/// order it will reach them in is known before it starts.
///
/// The motivating case is the profile inheritance graph. Adding or removing
/// one inheritance edge means walking `thread -> a queue it owns -> that
/// queue's owner -> the queue that owner is blocked on -> ...`, taking each
/// node's lock as it is reached, and mutating nothing until the whole chain is
/// held (a half-applied propagation is not a state any reader can be shown).
/// Two walks starting from different threads can meet the same two nodes in
/// opposite orders, which deadlocks any lock whose only offer is "wait until
/// it is yours".
///
/// `thread_lock` -- and replacing that lock is exactly why this facility
/// exists. This kernel does not want a global thread lock, so the per-object
/// locks have to carry an arbitration rule of their own.
///
/// ## The protocol
///
/// Every operation that needs a set of these locks first draws one token from
/// a global monotonically increasing counter, and uses *that same token* for
/// every lock in the set. A lock's state word is not a CPU id, the way
/// sync::SpinLock's is; it is the token of whoever holds it, which is what
/// makes arbitration possible: on a failed acquire the loser learns not just
/// "taken" but *who by*, ranked against itself.
///
/// Tokens are ranked by age -- a smaller value was handed out earlier and
/// wins. On a failed compare-exchange against observed token `X`, holding
/// token `T`:
///
///   - `T < X`: we are older, so we outrank the holder. Spin; the holder is
///     the one that has to give way, and it will.
///   - `T > X`: we are younger. Back off -- release *every* lock this
///     operation holds, then start the walk again. This is the case that
///     breaks the deadlock: the holder may be blocked on a lock we hold, and
///     since it outranks us, we are the one that yields.
///   - `T == X`: we already hold this lock, so the walk has come back around
///     to a node it has already visited. See Result::Cycle.
///
/// Two properties fall out of this, and both are worth stating because both
/// are easy to break by "improving" the code:
///
///   - **No deadlock.** A wait edge only ever points from a younger token to
///     an older one, and token values are totally ordered, so the wait graph
///     cannot contain a cycle.
///   - **No starvation.** Because backing off *keeps the original token*, a
///     retrying operation only grows older relative to everyone else. It
///     eventually holds the oldest live token in the system, at which point
///     nothing can make it back off again. Drawing a fresh token on retry
///     would look tidier and would turn this into a livelock: an unlucky
///     operation could be outranked forever.
///
/// The other half of the protocol lives in the caller, and this class cannot
/// enforce it: **while only part of the set is held, the state those locks
/// protect may be read but must not be written.** A back-off unwinds by
/// dropping locks, and it has no way to undo writes; anything already written
/// would be left visible to the operation that displaced us.
///
/// ## The lock and the transaction
///
/// A lock is a ChainLock<Transaction>: it is taken and released in the
/// transaction active on the caller's CPU, puts that transaction's token in its
/// word, and counts itself there. So no caller holds a token, a lock cannot be
/// taken outside a transaction or after its set was declared complete, and a
/// transaction that ends holding one traps. |Transaction| is the environment's
/// ChainLockTransaction, which keeps this library free of any environment: it
/// builds and is tested on the host, on a fake one.
///
/// A lock is not interrupt-safe by itself. Like any spin lock it is held with
/// local interrupts disabled -- a handler that reached for a lock held by the
/// CPU it interrupted would spin against a token that can never be released --
/// and the transaction's state saver is what sees to that.
namespace detail {
    /// This library has to be usable from the host unit tests, so it cannot
    /// reach for anything that panics through the kernel's console. Cases
    /// that are a programming error rather than a state a caller can be in
    /// use DEBUG_ASSERT (which compiles away where KERNEL_DEBUG_LEVEL is not
    /// defined at all, host builds included); this covers the few that must
    /// hold even in a release kernel, where stopping now beats corrupting the
    /// wait graph.
    FORCE_INLINE constexpr auto require(bool condition) noexcept -> void {
        if (!condition) {
            __builtin_trap();
        }
    }
} // namespace detail

/// The value a chain lock's state word carries: who holds it, and how old
/// that holder's claim is.
class ChainLockToken {
    using Self = ChainLockToken;

  public:
    /// One value has to mean "nobody", and zero is the only one that costs
    /// nothing: it is what a zero-initialized lock already holds, so a
    /// ChainLock needs no constructor to run before it is usable.
    static constexpr u64 UNLOCKED_VALUE = 0;

    /// The smallest token.
    static constexpr u64 FIRST_VALUE = UNLOCKED_VALUE + 1;

    /// How many of the smallest tokens are never drawn: an environment gives them out itself, to a
    /// holder that every drawn token has to give way to.
    static constexpr u64 RESERVED_VALUES = 4096;

    /// The first token ChainLockTokenGenerator hands out.
    static constexpr u64 FIRST_DRAWN_VALUE = FIRST_VALUE + RESERVED_VALUES;

    /// The reserved token number |index|.
    ///
    /// Pre:
    ///   - |index| is below RESERVED_VALUES, or the call traps.
    static constexpr auto reserved(u64 index) -> ChainLockToken {
        detail::require(index < RESERVED_VALUES);
        return ChainLockToken{FIRST_VALUE + index};
    }

    constexpr ChainLockToken() = default;

    explicit constexpr ChainLockToken(u64 value) : m_value(value) {}

    FORCE_INLINE constexpr auto value() const -> u64 {
        return m_value;
    }

    FORCE_INLINE constexpr auto is_valid() const -> bool {
        return m_value != UNLOCKED_VALUE;
    }

    [[nodiscard]]
    FORCE_INLINE
    constexpr auto is_reserved() const -> bool {
        return is_valid() && m_value < FIRST_DRAWN_VALUE;
    }

    /// Ordering is by age, and older is "less". Every ranking decision in the
    /// protocol is a comparison of two of these, so it is spelled once here
    /// rather than as bare integer comparisons at each site.
    friend constexpr auto operator<=>(Self, Self) = default;

  private:
    u64 m_value{UNLOCKED_VALUE};
};

/// Hands out the tokens the whole protocol is ordered by.
///
/// One counter for the entire system, and deliberately so: two counters would
/// produce two independent orderings, and a wait edge from one ordering to
/// the other could close a cycle. A token is never reused, which is what
/// lets an operation that keeps retrying eventually become the oldest one
/// alive -- see the starvation argument above.
///
/// The counter is bumped with relaxed ordering. It publishes nothing; the
/// only thing that has to be true is that no two draws return the same value,
/// which fetch_add gives on its own. At one draw per nanosecond a u64 takes
/// about 585 years to wrap, so the wrap is not handled.
class ChainLockTokenGenerator {
    template <typename Derived>
    friend class ChainLockTransaction;
    friend class ChainLockTestAccess;

    FORCE_INLINE
    static auto next() -> ChainLockToken {
        return ChainLockToken{NEXT_VALUE.fetch_add(1, std::memory_order_relaxed)};
    }

    static inline std::atomic<u64> NEXT_VALUE{ChainLockToken::FIRST_DRAWN_VALUE};
};

/// A chain lock of the transactions of type |Transaction|, which supplies `active_ref()` and
/// `struct Relax`: see "The lock and the transaction" above.
template <typename Transaction>
class TA_CAPABILITY("ChainLock") ChainLock {
    using Self = ChainLock;

  public:
    enum class Result {
        /// The lock is ours.
        Ok,

        /// Held by a younger transaction, which has to give way. Only
        /// try_acquire() reports this; the spinning entry points absorb it.
        Retry,

        /// Held by an older transaction. The caller must release every chain
        /// lock it holds and restart, keeping its token.
        Backoff,

        /// Held by *this* transaction: the walk has revisited a node.
        ///
        /// Reported rather than trapped because the graph is shaped by user
        /// space. A futex chain that loops back on itself is a program the
        /// kernel has to survive and report on, not a kernel bug, so the
        /// policy for it belongs to the caller that knows which operation
        /// was being attempted.
        Cycle,
    };

    ChainLock() = default;

    ~ChainLock() {
        detail::require(is_unlocked());
    }

    ChainLock(Self const &) = delete;
    ChainLock(Self &&) = delete;
    auto operator=(Self const &) -> Self & = delete;
    auto operator=(Self &&) -> Self & = delete;

    /// One attempt, no spinning.
    ///
    /// Returns:
    ///   - Ok: held, and counted in the transaction.
    ///   - Retry, Backoff or Cycle, by who holds it; nothing changed.
    ///
    /// Pre:
    ///   - a transaction is active and not finalized.
    auto try_acquire() -> Result {
        auto &transaction = Transaction::active_ref();
        auto const result = exchange_in(transaction.token());
        if (result == Result::Ok) {
            transaction.note_acquired();
        }
        return result;
    }

    /// Takes the lock for a walk, spinning only while the transaction is older than the holder.
    ///
    /// Returns:
    ///   - Ok: held.
    ///   - Backoff: the holder is older.
    ///   - Cycle: the transaction holds it already; nothing changed.
    ///
    /// Pre:
    ///   - a transaction is active and not finalized.
    [[nodiscard]]
    auto acquire_in_chain() -> Result {
        while (true) {
            auto const result = try_acquire();
            if (result != Result::Retry) {
                return result;
            }
            typename Transaction::Relax{}();
        }
    }

    /// acquire_in_chain() for a caller that cannot meet a cycle, and traps on one.
    ///
    /// Returns:
    ///   - true: held.
    ///   - false: the holder is older.
    [[nodiscard]]
    TA_TRY_ACQUIRE(true) auto acquire_or_backoff() -> bool {
        auto const result = acquire_in_chain();
        detail::require(result != Result::Cycle);
        return result == Result::Ok;
    }

    /// Takes the first lock of the transaction's set, spinning until it is ours.
    ///
    /// Behavior: waits whoever holds it, older or younger: with nothing else held there is nothing
    /// to give up.
    ///
    /// Pre:
    ///   - a transaction is active, not finalized, and holds no chain lock.
    TA_ACQUIRE()
    auto acquire_first_in_chain() -> void {
        auto &transaction = Transaction::active_ref();
        detail::require(transaction.num_locks_held() == 0);

        while (exchange_in(transaction.token()) != Result::Ok) {
            // A load keeps the line shared among the waiters until the holder writes it.
            do {
                typename Transaction::Relax{}();
            } while (!is_unlocked());
        }
        transaction.note_acquired();
    }

    /// Releases the lock.
    ///
    /// Behavior: a single release store is enough: these locks are pure spin locks with no waiter
    /// queue.
    ///
    /// Pre:
    ///   - the active transaction holds the lock.
    TA_RELEASE()
    auto release() -> void {
        DEBUG_ASSERT(is_held_by_active());
        Transaction::active_ref().note_released();
        m_state.store(ChainLockToken::UNLOCKED_VALUE, std::memory_order_release);
    }

    /// Puts the active transaction's token in the word of a held lock, in place of the one it was
    /// taken under: a lock carried across a context switch changes hands with its claim.
    ///
    /// Pre:
    ///   - the caller holds the lock.
    auto sync_token() -> void {
        DEBUG_ASSERT(!is_unlocked());
        // Publishes nothing: the lock stays held, and what its holder wrote is published by the
        // release.
        m_state.store(Transaction::active_ref().token().value(), std::memory_order_relaxed);
    }

    /// Whether the active transaction's token is the one in the word.
    FORCE_INLINE
    auto is_held_by_active() const -> bool {
        return m_state.load(std::memory_order_relaxed) == Transaction::active_ref().token().value();
    }

    FORCE_INLINE
    auto is_unlocked() const -> bool {
        return m_state.load(std::memory_order_relaxed) == ChainLockToken::UNLOCKED_VALUE;
    }

    /// The holder's token, for diagnostics only.
    ///
    /// Behavior: anything that acts on this value is racing: the holder may release between the
    /// load and the use.
    FORCE_INLINE
    auto holder() const -> ChainLockToken {
        return ChainLockToken{m_state.load(std::memory_order_relaxed)};
    }

  private:
    friend class ChainLockTestAccess;

    /// The whole protocol: one compare-exchange, and the ranking when it fails.
    auto exchange_in(ChainLockToken token) -> Result {
        DEBUG_ASSERT(token.is_valid());

        u64 observed = ChainLockToken::UNLOCKED_VALUE;
        if (m_state.compare_exchange_strong(observed, token.value(), std::memory_order_acquire,
                                            std::memory_order_acquire)) {
            return Result::Ok;
        }

        // The failure load is acquire rather than relaxed. Relaxed is very
        // likely sufficient -- the value is only compared against our own
        // token, and the decision it drives touches no state the holder
        // published -- but that argument has not been checked against a
        // memory model, and on the architectures this kernel targets an
        // acquire load costs nothing.
        // TODO: revisit with a standalone compare_exchange audit.
        auto const holder = ChainLockToken{observed};
        if (token < holder) {
            return Result::Retry;
        }
        if (holder < token) {
            return Result::Backoff;
        }
        return Result::Cycle;
    }

    static_assert(std::atomic<u64>::is_always_lock_free,
                  "a chain lock's state word is read on the contention path of every "
                  "acquire; a lock-free atomic is the entire point");

    std::atomic<u64> m_state{ChainLockToken::UNLOCKED_VALUE};
};

} // namespace concurrent

#endif // #ifndef CONCURRENT_CHAIN_LOCK_HPP
