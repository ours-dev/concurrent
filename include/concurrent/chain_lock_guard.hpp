/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
#ifndef CONCURRENT_CHAIN_LOCK_GUARD_HPP
#define CONCURRENT_CHAIN_LOCK_GUARD_HPP 1

#include <concurrent/chain_lock.hpp>

namespace concurrent {
/// Holds one chain lock of the active transaction for a scope.
template <typename Lock>
class TA_SCOPED_CAPABILITY ChainLockGuard {
    using Self = ChainLockGuard;

  public:
    struct DeferTag {};

    /// Names the lock without taking it, for acquire_or_backoff() or try_acquire().
    static constexpr DeferTag DEFER{};

    /// Takes |lock| as the first of the transaction's set, waiting for whoever holds it.
    ///
    /// Pre:
    ///   - the transaction holds no chain lock.
    explicit ChainLockGuard(Lock &lock) TA_ACQUIRE(lock) : m_lock(lock), m_held(true) {
        m_lock.acquire_first_in_chain();
    }

    ChainLockGuard(Lock &lock, DeferTag) TA_EXCLUDES(lock) : m_lock(lock) {}

    ~ChainLockGuard() TA_RELEASE() {
        if (m_held) {
            m_lock.release();
        }
    }

    ChainLockGuard(Self const &) = delete;
    auto operator=(Self const &) -> Self & = delete;

    /// Takes the lock as a further one of the set, waiting only for a younger holder.
    ///
    /// Returns:
    ///   - true: held.
    ///   - false: the holder is older; the attempt returns Action::Backoff.
    [[nodiscard]]
    TA_TRY_ACQUIRE(true) auto acquire_or_backoff() -> bool {
        m_held = m_lock.acquire_or_backoff();
        return m_held;
    }

    /// Takes the lock if it is free.
    [[nodiscard]]
    TA_TRY_ACQUIRE(true) auto try_acquire() -> bool {
        m_held = m_lock.try_acquire() == Lock::Result::Ok;
        return m_held;
    }

    TA_RELEASE() auto release() -> void {
        detail::require(m_held);
        m_lock.release();
        m_held = false;
    }

  private:
    Lock &m_lock;
    bool m_held{false};
};

} // namespace concurrent

#endif // #ifndef CONCURRENT_CHAIN_LOCK_GUARD_HPP
