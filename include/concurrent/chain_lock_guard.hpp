/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
#ifndef CONCURRENT_CHAIN_LOCK_GUARD_HPP
#define CONCURRENT_CHAIN_LOCK_GUARD_HPP 1

#include <concurrent/chain_lock.hpp>
#include <concurrent/chain_lock_transaction.hpp>

namespace concurrent {
/// Holds one chain lock of the active |Transaction| for a scope.
template <typename Transaction, typename Lock = ChainLock>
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
    explicit ChainLockGuard(Lock &lock) TA_ACQUIRE(lock) : m_lock(lock) {
        auto &transaction = Transaction::active_ref();
        detail::require(transaction.num_locks_held() == 0);

        m_lock.acquire_first_in_chain(transaction.token(), typename Transaction::Relax{});
        note_held();
    }

    ChainLockGuard(Lock &lock, DeferTag) TA_EXCLUDES(lock) : m_lock(lock) {}

    ~ChainLockGuard() TA_RELEASE() {
        if (m_held) {
            release();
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
        auto const token = Transaction::active_ref().token();
        if (!m_lock.acquire_or_backoff(token, typename Transaction::Relax{})) {
            return false;
        }
        note_held();
        return true;
    }

    /// Takes the lock if it is free.
    [[nodiscard]]
    TA_TRY_ACQUIRE(true) auto try_acquire() -> bool {
        if (m_lock.try_acquire(Transaction::active_ref().token()) != Lock::Result::Ok) {
            return false;
        }
        note_held();
        return true;
    }

    TA_RELEASE() auto release() -> void {
        detail::require(m_held);
        auto &transaction = Transaction::active_ref();

        m_lock.release(transaction.token());
        transaction.note_released();
        m_held = false;
    }

  private:
    auto note_held() -> void {
        Transaction::active_ref().note_acquired();
        m_held = true;
    }

    Lock &m_lock;
    bool m_held{false};
};

} // namespace concurrent

#endif // #ifndef CONCURRENT_CHAIN_LOCK_GUARD_HPP
