/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
///
/// The chain lock protocol is a decision table over two token values, so the
/// interesting half of it is testable without a second thread: hold a lock
/// under one token and attempt it under another, and check which of the four
/// results comes back. What that cannot cover is the part that only shows up
/// under real concurrency -- that two CPUs walking a graph in opposite orders
/// both finish. That takes a model of the protocol or a run on several CPUs.

#include <cassert>

#include <concurrent/chain_lock.hpp>

namespace {

using concurrent::ChainLock;
using concurrent::ChainLockToken;
using concurrent::ChainLockTokenGenerator;

using Result = ChainLock::Result;

/// The spin hint the kernel would supply. Every acquisition in this test is
/// uncontended or already decided, so it must never run; counting the calls
/// turns "did we spin when we should not have" into an assertion.
struct CountingRelax {
    auto operator()() -> void {
        calls += 1;
    }

    unsigned calls{0};
};

static_assert(ChainLockToken{}.value() == ChainLockToken::UNLOCKED_VALUE);
static_assert(!ChainLockToken{}.is_valid());
static_assert(ChainLockToken{ChainLockToken::FIRST_VALUE}.is_valid());
static_assert(ChainLockToken{1} < ChainLockToken{2}, "older tokens compare less");
static_assert(ChainLockToken{2} == ChainLockToken{2});

auto test_tokens_are_unique_and_increasing() -> void {
    auto const first = ChainLockTokenGenerator::next();
    auto const second = ChainLockTokenGenerator::next();
    auto const third = ChainLockTokenGenerator::next();

    assert(first.is_valid() && second.is_valid() && third.is_valid());
    assert(first < second);
    assert(second < third);
}

auto test_uncontended_round_trip() -> void {
    ChainLock lock;
    auto const token = ChainLockTokenGenerator::next();
    CountingRelax relax;

    assert(lock.is_unlocked());
    assert(!lock.is_held_by(token));

    lock.acquire_first_in_chain(token, relax);
    assert(!lock.is_unlocked());
    assert(lock.is_held_by(token));
    assert(lock.holder() == token);
    assert(relax.calls == 0);

    lock.release(token);
    assert(lock.is_unlocked());
}

/// The arbitration table, one row at a time.
auto test_arbitration() -> void {
    auto const older = ChainLockTokenGenerator::next();
    auto const younger = ChainLockTokenGenerator::next();
    assert(older < younger);

    ChainLock lock;
    CountingRelax relax;
    lock.acquire_first_in_chain(younger, relax);

    // Held by the younger: the older transaction outranks it and is told to
    // keep trying rather than to unwind.
    assert(lock.try_acquire(older) == Result::Retry);

    // The holder meeting its own token is a revisited node, not contention.
    assert(lock.try_acquire(younger) == Result::Cycle);

    lock.release(younger);

    lock.acquire_first_in_chain(older, relax);

    // Held by the older: the younger transaction has to back off.
    assert(lock.try_acquire(younger) == Result::Backoff);
    assert(!lock.acquire_or_backoff(younger, relax));
    assert(relax.calls == 0);

    lock.release(older);
    assert(lock.acquire_or_backoff(younger, relax));
    lock.release(younger);
}

/// The first lock of a walk waits whoever holds it. With nothing else held
/// there is nothing to give up, so an older holder is waited for too: the walk's
/// token is younger than every token drawn before it, the common case of
/// contention.
auto test_first_lock_waits_for_an_older_holder() -> void {
    auto const older = ChainLockTokenGenerator::next();
    auto const younger = ChainLockTokenGenerator::next();

    ChainLock lock;
    CountingRelax unused;
    lock.acquire_first_in_chain(older, unused);

    // The holder lets go from inside the waiter's spin, so one thread is enough
    // and the order is fixed.
    auto spins = 0u;
    lock.acquire_first_in_chain(younger, [&] {
        if (spins++ == 0) {
            lock.release(older);
        }
    });

    assert(spins == 1);
    assert(lock.is_held_by(younger));
    lock.release(younger);
}

/// The situation the whole facility exists for: two operations reaching the
/// same pair of nodes in opposite orders. Driven by hand here, so the
/// interleaving is the worst one rather than whichever one the scheduler
/// happens to produce.
auto test_opposite_order_walk_resolves() -> void {
    ChainLock first_node;
    ChainLock second_node;
    CountingRelax relax;

    auto const older = ChainLockTokenGenerator::next();
    auto const younger = ChainLockTokenGenerator::next();

    // The older walk takes first_node; the younger walk takes second_node.
    // Under plain spin locks this is already the deadlock.
    first_node.acquire_first_in_chain(older, relax);
    second_node.acquire_first_in_chain(younger, relax);

    // The younger walk reaches for first_node and is sent away. It has to
    // drop what it holds -- that is the part no lock can enforce.
    assert(!first_node.acquire_or_backoff(younger, relax));
    second_node.release(younger);

    // Which is what lets the older walk complete.
    assert(second_node.acquire_or_backoff(older, relax));
    first_node.release(older);
    second_node.release(older);

    // And now the younger walk, retrying with the same token it started
    // with, gets both.
    assert(first_node.acquire_or_backoff(younger, relax));
    assert(second_node.acquire_or_backoff(younger, relax));
    first_node.release(younger);
    second_node.release(younger);

    assert(relax.calls == 0);
}

auto test_a_holder_renames_its_token() -> void {
    ChainLock lock;
    auto const drawn = ChainLockTokenGenerator::next();
    auto const walker = ChainLockTokenGenerator::next();
    auto const reserved = ChainLockToken::reserved(0);

    assert(lock.try_acquire(drawn) == ChainLock::Result::Ok);
    assert(lock.try_acquire(walker) == ChainLock::Result::Backoff);

    lock.sync_token(reserved);
    assert(lock.is_held_by(reserved));
    assert(lock.try_acquire(walker) == ChainLock::Result::Backoff);

    lock.sync_token(ChainLockTokenGenerator::next());
    assert(lock.try_acquire(walker) == ChainLock::Result::Retry);
    lock.release(lock.holder());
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
