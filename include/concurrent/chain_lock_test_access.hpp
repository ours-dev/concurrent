/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
#ifndef CONCURRENT_CHAIN_LOCK_TEST_ACCESS_HPP
#define CONCURRENT_CHAIN_LOCK_TEST_ACCESS_HPP 1

#include <concurrent/chain_lock.hpp>

namespace concurrent {
/// For tests only: lets one CPU stand for a second holder, by writing a token of the test's own
/// choosing into a lock's word, outside any transaction and counted in none.
class ChainLockTestAccess {
  public:
    /// A token, younger than every one drawn before it.
    static auto draw() -> ChainLockToken {
        return ChainLockTokenGenerator::next();
    }

    /// One attempt at |lock| under |token|, ranked as any other.
    template <typename Transaction>
    static auto hold(ChainLock<Transaction> &lock, ChainLockToken token) ->
        typename ChainLock<Transaction>::Result {
        return lock.exchange_in(token);
    }

    /// Frees a lock taken by hold().
    template <typename Transaction>
    static auto drop(ChainLock<Transaction> &lock) -> void {
        lock.m_state.store(ChainLockToken::UNLOCKED_VALUE, std::memory_order_release);
    }
};

} // namespace concurrent

#endif // #ifndef CONCURRENT_CHAIN_LOCK_TEST_ACCESS_HPP
