/// SPDX-License-Identifier: MIT
/// Copyright (c) 2026 ours Developers
///
/// The chain lock transaction on a fake environment: one CPU, whose interrupt
/// flag and active-transaction slot are plain variables. Another CPU is played
/// by the hook run while the transaction is between two attempts.

#include <concurrent/chain_lock_guard.hpp>
#include <concurrent/chain_lock_test_access.hpp>
#include <concurrent/chain_lock_transaction.hpp>

#include <functional>

#include <gtest/gtest.h>

// gtest's TEST_F expands to a leading return type.
// NOLINTBEGIN(modernize-use-trailing-return-type)
namespace {

using concurrent::ChainLockTestAccess;
using concurrent::ChainLockToken;

struct InterruptsOff {};

class FakeTransaction;

struct FakeCpu {
    bool interrupts{true};
    FakeTransaction *active{nullptr};
    std::function<void()> between_attempts;
    std::function<void()> on_spin;
};

FakeCpu CPU;

class FakeTransaction: public concurrent::ChainLockTransaction<FakeTransaction> {
  public:
    template <typename Tag>
    struct StateSaver;

    struct Relax {
        auto operator()() const -> void {
            if (CPU.on_spin) {
                CPU.on_spin();
            }
        }
    };

    static auto active() -> FakeTransaction * {
        return CPU.active;
    }

    static auto set_active(FakeTransaction *transaction) -> void {
        CPU.active = transaction;
    }
};

template <>
struct FakeTransaction::StateSaver<InterruptsOff> {
    StateSaver() : saved(CPU.interrupts) {
        CPU.interrupts = false;
    }

    ~StateSaver() {
        CPU.interrupts = saved;
    }

    auto relax() -> void {
        CPU.interrupts = saved;
        if (CPU.between_attempts) {
            CPU.between_attempts();
        }
        CPU.interrupts = false;
    }

    bool saved;
};

using ChainLock = concurrent::ChainLock<FakeTransaction>;
using Guard = concurrent::ChainLockGuard<ChainLock>;
template <typename T = FakeTransaction::Done>
using Result = FakeTransaction::Result<T>;
using Action = FakeTransaction::Action;

template <typename Attempt>
auto until_done(Attempt &&attempt) {
    return FakeTransaction::until_done(InterruptsOff{}, attempt);
}

class ChainLockTransactionTest: public testing::Test {
  protected:
    void SetUp() override {
        CPU = FakeCpu{};
    }
};

TEST_F(ChainLockTransactionTest, AnAttemptRunsUnderAnActiveTransactionWithItsStateSaved) {
    ChainLock lock;

    auto const value = until_done([&]() -> Result<int> {
        EXPECT_FALSE(CPU.interrupts);
        EXPECT_NE(FakeTransaction::active(), nullptr);

        Guard const guard{lock};
        EXPECT_EQ(FakeTransaction::active_ref().num_locks_held(), 1u);
        EXPECT_TRUE(lock.is_held_by_active());
        return 7;
    });

    EXPECT_EQ(value, 7);
    EXPECT_TRUE(CPU.interrupts);
    EXPECT_EQ(FakeTransaction::active(), nullptr);
    EXPECT_TRUE(lock.is_unlocked());
}

TEST_F(ChainLockTransactionTest, AnAttemptMayReturnNothing) {
    auto runs = 0;
    until_done([&]() -> Result<> {
        ++runs;
        return FakeTransaction::Done{};
    });
    EXPECT_EQ(runs, 1);
}

TEST_F(ChainLockTransactionTest, ABackoffKeepsTheTokenAndRestoresTheSavedState) {
    // Drawn before the transaction's, so older: the transaction has to give way.
    auto const older = ChainLockTestAccess::draw();

    ChainLock first;
    ChainLock second;
    ASSERT_EQ(ChainLockTestAccess::hold(second, older), ChainLock::Result::Ok);

    auto backoffs = 0;
    CPU.between_attempts = [&] {
        ++backoffs;
        EXPECT_TRUE(CPU.interrupts);
        EXPECT_EQ(FakeTransaction::active(), nullptr);
        EXPECT_TRUE(first.is_unlocked());
        ChainLockTestAccess::drop(second);
    };

    ChainLockToken tokens[2];
    auto attempts = 0;
    until_done([&]() -> Result<> {
        tokens[attempts++] = FakeTransaction::active_ref().token();

        Guard const first_guard{first};
        Guard second_guard{second, Guard::DEFER};
        if (!second_guard.acquire_or_backoff()) {
            return Action::Backoff;
        }
        return FakeTransaction::Done{};
    });

    EXPECT_EQ(backoffs, 1);
    EXPECT_EQ(attempts, 2);
    EXPECT_EQ(tokens[0], tokens[1]);
    EXPECT_TRUE(CPU.interrupts);
    EXPECT_TRUE(first.is_unlocked());
    EXPECT_TRUE(second.is_unlocked());
}

TEST_F(ChainLockTransactionTest, UntilDoneUnderACallersStateLeavesItSaved) {
    // Drawn before the transaction's, so older: the transaction has to give way.
    auto const older = ChainLockTestAccess::draw();

    ChainLock first;
    ChainLock second;
    ASSERT_EQ(ChainLockTestAccess::hold(second, older), ChainLock::Result::Ok);

    auto interrupts_between = false;
    CPU.between_attempts = [&] {
        interrupts_between = CPU.interrupts;
        ChainLockTestAccess::drop(second);
    };

    {
        FakeTransaction::StateSaver<InterruptsOff> saver;
        FakeTransaction::until_done_under(saver, [&]() -> Result<> {
            Guard const first_guard{first};
            Guard second_guard{second, Guard::DEFER};
            if (!second_guard.acquire_or_backoff()) {
                return Action::Backoff;
            }
            return FakeTransaction::Done{};
        });
        EXPECT_TRUE(interrupts_between) << "the caller's state is back between two attempts";
        EXPECT_FALSE(CPU.interrupts) << "and still saved when the last one has returned";
        EXPECT_EQ(FakeTransaction::active(), nullptr);
    }
    EXPECT_TRUE(CPU.interrupts) << "until the caller's saver goes";
}

TEST_F(ChainLockTransactionTest, TheFirstLockWaitsForAnOlderHolder) {
    auto const older = ChainLockTestAccess::draw();

    ChainLock lock;
    ASSERT_EQ(ChainLockTestAccess::hold(lock, older), ChainLock::Result::Ok);
    CPU.on_spin = [&] { ChainLockTestAccess::drop(lock); };

    until_done([&]() -> Result<> {
        Guard const guard{lock};
        return FakeTransaction::Done{};
    });

    EXPECT_TRUE(lock.is_unlocked());
}

TEST_F(ChainLockTransactionTest, AGuardReleasesOnceWhetherAskedToOrNot) {
    ChainLock first;
    ChainLock held;
    auto const other = ChainLockTestAccess::draw();
    ASSERT_EQ(ChainLockTestAccess::hold(held, other), ChainLock::Result::Ok);

    until_done([&]() -> Result<> {
        Guard guard{first};
        guard.release();
        EXPECT_TRUE(first.is_unlocked());
        EXPECT_EQ(FakeTransaction::active_ref().num_locks_held(), 0u);

        Guard refused{held, Guard::DEFER};
        EXPECT_FALSE(refused.try_acquire());
        EXPECT_EQ(FakeTransaction::active_ref().num_locks_held(), 0u);
        return FakeTransaction::Done{};
    });

    ChainLockTestAccess::drop(held);
}

TEST_F(ChainLockTransactionTest, RestartOpensAFinalizedTransactionAgain) {
    ChainLock first;
    ChainLock second;

    until_done([&]() -> Result<> {
        auto &transaction = FakeTransaction::active_ref();
        Guard const first_guard{first};

        FakeTransaction::finalize();
        EXPECT_TRUE(transaction.is_finalized());
        FakeTransaction::restart();
        EXPECT_FALSE(transaction.is_finalized());

        Guard second_guard{second, Guard::DEFER};
        EXPECT_TRUE(second_guard.try_acquire());
        return FakeTransaction::Done{};
    });
}

TEST_F(ChainLockTransactionTest, ReservedTokensAreOlderThanDrawnOnes) {
    auto const oldest = ChainLockToken::reserved(0);
    auto const youngest = ChainLockToken::reserved(ChainLockToken::RESERVED_VALUES - 1);
    auto const drawn = ChainLockTestAccess::draw();

    EXPECT_TRUE(oldest.is_reserved());
    EXPECT_TRUE(youngest.is_reserved());
    EXPECT_FALSE(drawn.is_reserved());
    EXPECT_FALSE(ChainLockToken{}.is_reserved());
    EXPECT_LT(oldest, youngest);
    EXPECT_LT(youngest, drawn);

    ChainLock lock;
    ASSERT_EQ(ChainLockTestAccess::hold(lock, youngest), ChainLock::Result::Ok);
    EXPECT_EQ(ChainLockTestAccess::hold(lock, drawn), ChainLock::Result::Backoff);
    ChainLockTestAccess::drop(lock);
}

TEST_F(ChainLockTransactionTest, ASwitchBorrowsTheReservedTokenAndGivesTheTransactionBack) {
    until_done([]() -> Result<> {
        auto &transaction = FakeTransaction::active_ref();
        auto const drawn = transaction.token();

        auto const saved = FakeTransaction::save_and_use_reserved_token(3);
        EXPECT_EQ(transaction.token(), ChainLockToken::reserved(3));
        EXPECT_EQ(FakeTransaction::active(), &transaction);

        // The thread switched to has the CPU's slot meanwhile.
        CPU.active = nullptr;
        FakeTransaction::restore(saved);
        EXPECT_EQ(FakeTransaction::active(), &transaction);
        EXPECT_EQ(transaction.token(), drawn);
        return FakeTransaction::Done{};
    });
}

TEST_F(ChainLockTransactionTest, AThreadThatNeverSavedEmptiesTheSlot) {
    until_done([]() -> Result<> {
        // What the slot holds when such a thread is switched to from this one.
        auto const mine = FakeTransaction::save_and_use_reserved_token(1);
        FakeTransaction::restore({});
        EXPECT_EQ(FakeTransaction::active(), nullptr);

        FakeTransaction::restore(mine);
        return FakeTransaction::Done{};
    });
}

using ChainLockTransactionDeathTest = ChainLockTransactionTest;

TEST_F(ChainLockTransactionDeathTest, TransactionsDoNotNest) {
    EXPECT_DEATH(until_done([]() -> Result<> {
                     until_done([]() -> Result<> { return FakeTransaction::Done{}; });
                     return FakeTransaction::Done{};
                 }),
                 "");
}

TEST_F(ChainLockTransactionDeathTest, NothingIsAcquiredAfterFinalize) {
    ChainLock lock;
    EXPECT_DEATH(until_done([&]() -> Result<> {
                     FakeTransaction::finalize();
                     Guard const guard{lock};
                     return FakeTransaction::Done{};
                 }),
                 "");
}

TEST_F(ChainLockTransactionDeathTest, AChainLockIsTakenOnlyInATransaction) {
    ChainLock lock;
    EXPECT_DEATH(static_cast<void>(lock.try_acquire()), "");
}

TEST_F(ChainLockTransactionDeathTest, ATransactionEndsHoldingNoLock) {
    ChainLock lock;
    EXPECT_DEATH(until_done([&]() -> Result<> {
                     EXPECT_EQ(lock.try_acquire(), ChainLock::Result::Ok);
                     return FakeTransaction::Done{};
                 }),
                 "");
}

TEST_F(ChainLockTransactionDeathTest, OnlyAnActiveTransactionIsSaved) {
    EXPECT_DEATH(static_cast<void>(FakeTransaction::save_and_use_reserved_token(0)), "");
}

TEST_F(ChainLockTransactionDeathTest, ATransactionIsSavedForOneSwitchAtATime) {
    EXPECT_DEATH(until_done([]() -> Result<> {
                     static_cast<void>(FakeTransaction::save_and_use_reserved_token(0));
                     static_cast<void>(FakeTransaction::save_and_use_reserved_token(0));
                     return FakeTransaction::Done{};
                 }),
                 "");
}

TEST_F(ChainLockTransactionDeathTest, FinalizeAndRestartTakeTurns) {
    EXPECT_DEATH(until_done([]() -> Result<> {
                     FakeTransaction::finalize();
                     FakeTransaction::finalize();
                     return FakeTransaction::Done{};
                 }),
                 "");
    EXPECT_DEATH(until_done([]() -> Result<> {
                     FakeTransaction::restart();
                     return FakeTransaction::Done{};
                 }),
                 "");
}

TEST_F(ChainLockTransactionDeathTest, TheFirstLockIsTakenWithNoneHeld) {
    ChainLock first;
    ChainLock second;
    EXPECT_DEATH(until_done([&]() -> Result<> {
                     Guard const first_guard{first};
                     Guard const second_guard{second};
                     return FakeTransaction::Done{};
                 }),
                 "");
}

TEST_F(ChainLockTransactionDeathTest, ABackoffOrAnEndWithALockHeldTraps) {
    EXPECT_DEATH(until_done([]() -> Result<> {
                     FakeTransaction::active_ref().note_acquired();
                     return Action::Backoff;
                 }),
                 "");
    EXPECT_DEATH(until_done([]() -> Result<> {
                     FakeTransaction::active_ref().note_acquired();
                     return FakeTransaction::Done{};
                 }),
                 "");
}

} // namespace
// NOLINTEND(modernize-use-trailing-return-type)
