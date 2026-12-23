/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
///
/// The chain lock protocol is a decision table over two token values, so the
/// interesting half of it is testable without a second thread: hold a lock
/// under one token, attempt it from a transaction with another, and check
/// which of the four results comes back. What that cannot cover is the part
/// that only shows up under real concurrency -- that two CPUs walking a graph
/// in opposite orders both finish. That takes a model of the protocol or a run
/// on several CPUs.

#include <concurrent/chain_lock_test_access.hpp>
#include <concurrent/chain_lock_transaction.hpp>

#include <functional>
#include <optional>

#include <cassert>

namespace {

using concurrent::ChainLockTestAccess;
using concurrent::ChainLockToken;

/// What a waiter does between two looks at a lock: counted, so that "did we
/// spin when we should not have" is an assertion, and where a test lets go of
/// the lock being waited for.
struct Spins {
    unsigned count{0};
    std::function<void()> on_spin;
};

Spins SPINS;

/// One CPU: a slot for the active transaction. A second transaction is begun
/// by emptying the slot first, and switching the slot stands for switching CPU.
class Transaction: public concurrent::ChainLockTransaction<Transaction> {
  public:
    struct Relax {
        auto operator()() const -> void {
            ++SPINS.count;
            if (SPINS.on_spin) {
                SPINS.on_spin();
            }
        }
    };

    static auto active() -> Transaction * {
        return SLOT;
    }

    static auto set_active(Transaction *transaction) -> void {
        SLOT = transaction;
    }

  private:
    static inline Transaction *SLOT{nullptr};
};

using ChainLock = concurrent::ChainLock<Transaction>;
using Result = ChainLock::Result;

static_assert(ChainLockToken{}.value() == ChainLockToken::UNLOCKED_VALUE);
static_assert(!ChainLockToken{}.is_valid());
static_assert(ChainLockToken{ChainLockToken::FIRST_VALUE}.is_valid());
static_assert(ChainLockToken{1} < ChainLockToken{2}, "older tokens compare less");
static_assert(ChainLockToken{2} == ChainLockToken{2});

auto test_tokens_are_unique_and_increasing() -> void {
    auto const first = ChainLockTestAccess::draw();
    Transaction const transaction;
    auto const third = ChainLockTestAccess::draw();

    assert(first.is_valid() && third.is_valid());
    assert(first < transaction.token());
    assert(transaction.token() < third);
}

auto test_uncontended_round_trip() -> void {
    ChainLock lock;
    Transaction transaction;
    SPINS = {};

    assert(lock.is_unlocked());
    assert(!lock.is_held_by_active());

    lock.acquire_first_in_chain();
    assert(!lock.is_unlocked());
    assert(lock.is_held_by_active());
    assert(lock.holder() == transaction.token());
    assert(transaction.num_locks_held() == 1);
    assert(SPINS.count == 0);

    lock.release();
    assert(lock.is_unlocked());
    assert(transaction.num_locks_held() == 0);
}

/// The arbitration table, one row at a time.
auto test_arbitration() -> void {
    ChainLock lock;
    auto const older = ChainLockTestAccess::draw();
    Transaction transaction;
    auto const younger = ChainLockTestAccess::draw();
    SPINS = {};

    // Held by the younger: the transaction outranks it and is told to keep
    // trying rather than to unwind.
    assert(ChainLockTestAccess::hold(lock, younger) == Result::Ok);
    assert(lock.try_acquire() == Result::Retry);
    ChainLockTestAccess::drop(lock);

    // Held by the older: the transaction has to back off.
    assert(ChainLockTestAccess::hold(lock, older) == Result::Ok);
    assert(lock.try_acquire() == Result::Backoff);
    assert(!lock.acquire_or_backoff());
    assert(SPINS.count == 0);
    assert(transaction.num_locks_held() == 0);
    ChainLockTestAccess::drop(lock);

    // Met again by the holder: a revisited node, not contention, and counted once.
    assert(lock.acquire_or_backoff());
    assert(lock.try_acquire() == Result::Cycle);
    assert(transaction.num_locks_held() == 1);
    lock.release();
}

/// The first lock of a walk waits whoever holds it. With nothing else held
/// there is nothing to give up, so an older holder is waited for too: the walk's
/// token is younger than every token drawn before it, the common case of
/// contention.
auto test_first_lock_waits_for_an_older_holder() -> void {
    ChainLock lock;
    auto const older = ChainLockTestAccess::draw();
    Transaction transaction;
    assert(ChainLockTestAccess::hold(lock, older) == Result::Ok);

    // The holder lets go from inside the waiter's spin, so one thread is enough
    // and the order is fixed.
    SPINS = {};
    SPINS.on_spin = [&] { ChainLockTestAccess::drop(lock); };
    lock.acquire_first_in_chain();

    assert(SPINS.count == 1);
    assert(lock.is_held_by_active());
    lock.release();
}

/// The situation the whole facility exists for: two operations reaching the
/// same pair of nodes in opposite orders. Driven by hand here, so the
/// interleaving is the worst one rather than whichever one the scheduler
/// happens to produce.
auto test_opposite_order_walk_resolves() -> void {
    ChainLock first_node;
    ChainLock second_node;
    SPINS = {};

    // Two walks on two CPUs, the older begun first. The slot is pointed at whichever runs, and is
    // the one that ends when a transaction is destroyed.
    std::optional<Transaction> older{std::in_place};
    Transaction::set_active(nullptr);
    std::optional<Transaction> younger{std::in_place};
    auto const run_as = [](std::optional<Transaction> &walk) { Transaction::set_active(&*walk); };

    // The older walk takes first_node; the younger walk takes second_node.
    // Under plain spin locks this is already the deadlock.
    run_as(older);
    first_node.acquire_first_in_chain();
    run_as(younger);
    second_node.acquire_first_in_chain();

    // The younger walk reaches for first_node and is sent away. It has to
    // drop what it holds -- that is the part no lock can enforce.
    assert(!first_node.acquire_or_backoff());
    second_node.release();

    // Which is what lets the older walk complete.
    run_as(older);
    assert(second_node.acquire_or_backoff());
    first_node.release();
    second_node.release();

    // And now the younger walk, retrying with the same token it started
    // with, gets both.
    run_as(younger);
    assert(first_node.acquire_or_backoff());
    assert(second_node.acquire_or_backoff());
    first_node.release();
    second_node.release();

    assert(SPINS.count == 0);

    younger.reset();
    run_as(older);
}

/// A lock carried across a switch goes under the reserved token and comes back.
auto test_a_holder_renames_its_token() -> void {
    ChainLock lock;
    auto const walker = ChainLockTestAccess::draw();
    Transaction transaction;
    auto const drawn = transaction.token();

    lock.acquire_first_in_chain();

    auto const saved = Transaction::save_and_use_reserved_token(0);
    lock.sync_token();
    assert(lock.holder() == ChainLockToken::reserved(0));
    assert(ChainLockTestAccess::hold(lock, walker) == Result::Backoff);

    Transaction::restore(saved);
    lock.sync_token();
    assert(lock.holder() == drawn);
    assert(ChainLockTestAccess::hold(lock, walker) == Result::Retry);

    lock.release();
    assert(lock.is_unlocked());
}

} // namespace

auto main() -> int {
    test_tokens_are_unique_and_increasing();
    test_uncontended_round_trip();
    test_arbitration();
    test_first_lock_waits_for_an_older_holder();
    test_opposite_order_walk_resolves();
    test_a_holder_renames_its_token();
    return 0;
}
