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
/// ## What this class deliberately is not
///
/// It knows nothing about transactions. A wrapped design threads every lock
/// over a `Transaction` type that supplies the active token and the debug
/// accounting, so the lock can assert on its own that a first-in-chain
/// acquisition holds nothing else. Here the token is an explicit argument and
/// the bookkeeping -- which token is current on this CPU, how many locks it
/// holds, whether it has already begun mutating -- belongs to the transaction
/// layer above, which holds locks rather than being woven into them. That
/// keeps this library free of any environment: it builds and is tested on the
/// host, with no per-CPU state and no kernel headers behind it.
///
/// It is also not interrupt-safe by itself. Like any spin lock, a chain lock
/// must be held with local interrupts disabled -- an interrupt handler that
/// reached for a lock held by the CPU it interrupted would spin against a
/// token that can never be released. Enforcing that is the transaction
/// layer's job as well.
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
  public:
    FORCE_INLINE static auto next() -> ChainLockToken {
        return ChainLockToken{NEXT_VALUE.fetch_add(1, std::memory_order_relaxed)};
    }

  private:
    static inline std::atomic<u64> NEXT_VALUE{ChainLockToken::FIRST_DRAWN_VALUE};
};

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

    /// One attempt, no spinning. The whole protocol is this function; the
    /// others are loops around it.
    auto try_acquire(ChainLockToken token) -> Result {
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

    /// Acquires, spinning while we outrank the holder, and reports whether
    /// the caller has to unwind.
    ///
    /// |relax| is the spin-loop hint -- `arch::spin_loop_hint()` in the
    /// kernel, a no-op in the host tests. It is a function parameter rather
    /// than a template parameter on the class so that one ChainLock type
    /// serves every caller: making it part of the type would fork the lock
    /// into as many incompatible types as there are hints, and a lock's
    /// identity has nothing to do with how a waiter passes the time.
    template <typename Relax>
    [[nodiscard]]
    TA_TRY_ACQUIRE(true) auto acquire_or_backoff(ChainLockToken token, Relax &&relax) -> bool {
        while (true) {
            switch (try_acquire(token)) {
                case Result::Ok:
                    return true;
                case Result::Retry:
                    relax();
                    continue;
                case Result::Backoff:
                    return false;
                case Result::Cycle:
                    // Reaching a cycle here means the caller walked into a
                    // node it had already locked without noticing. Callers
                    // that can legitimately meet one must use try_acquire()
                    // and answer for it.
                    detail::require(false);
                    return false;
            }
        }
    }

    /// Acquires the first lock of a chain, spinning until it is ours.
    ///
    /// Behavior: waits whoever holds it, older or younger. Traps when |token|
    /// holds it already.
    ///
    /// Pre:
    ///   - the caller holds no other chain lock.
    template <typename Relax>
    TA_ACQUIRE()
    auto acquire_first_in_chain(ChainLockToken token, Relax &&relax) -> void {
        while (true) {
            auto const result = try_acquire(token);
            if (result == Result::Ok) {
                return;
            }

            // With nothing else held there is nothing to give up, so Backoff is
            // waited out like Retry. A cycle means this was not the first lock.
            detail::require(result != Result::Cycle);

            // A load keeps the line shared among the waiters until the holder writes it.
            do {
                relax();
            } while (!is_unlocked());
        }
    }

    /// Puts |token| in the word of a held lock, in place of the one it was taken under: a holder
    /// that changes its own claim, as one does across a context switch.
    ///
    /// Pre:
    ///   - the caller holds the lock.
    auto sync_token(ChainLockToken token) -> void {
        DEBUG_ASSERT(token.is_valid() && !is_unlocked());
        // Publishes nothing: the lock stays held, and what its holder wrote is published by the
        // release.
        m_state.store(token.value(), std::memory_order_relaxed);
    }

    /// Releases the lock, which must be held under |token|. A single release
    /// store is enough: these locks are pure spin locks with no waiter queue.
    TA_RELEASE()
    auto release(ChainLockToken token) -> void {
        DEBUG_ASSERT(is_held_by(token));
        // The token is the assertion's only reader, and DEBUG_ASSERT compiles
        // away entirely where KERNEL_DEBUG_LEVEL is undefined -- the host
        // tests -- so say out loud that dropping it there is intended.
        static_cast<void>(token);

        m_state.store(ChainLockToken::UNLOCKED_VALUE, std::memory_order_release);
    }

    FORCE_INLINE auto is_held_by(ChainLockToken token) const -> bool {
        return m_state.load(std::memory_order_relaxed) == token.value();
    }

    FORCE_INLINE auto is_unlocked() const -> bool {
        return m_state.load(std::memory_order_relaxed) == ChainLockToken::UNLOCKED_VALUE;
    }

    /// The holder's token, for diagnostics only. Anything that acts on this
    /// value is racing: the holder may release between the load and the use.
    FORCE_INLINE auto holder() const -> ChainLockToken {
        return ChainLockToken{m_state.load(std::memory_order_relaxed)};
    }

  private:
    static_assert(std::atomic<u64>::is_always_lock_free,
                  "a chain lock's state word is read on the contention path of every "
                  "acquire; a lock-free atomic is the entire point");

    std::atomic<u64> m_state{ChainLockToken::UNLOCKED_VALUE};
};

} // namespace concurrent

#endif // #ifndef CONCURRENT_CHAIN_LOCK_HPP
