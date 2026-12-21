#include "../Source/UnrealMobileBench/BenchFootprintSchedule.h"

#include <cassert>
#include <cstdio>

namespace
{
using namespace BenchFootprint;

struct ReplayFixture
{
    Schedule Window;
    int ClockReads = 0;
    int Queries = 0;

    explicit ReplayFixture(int Duration) : Window(Duration) {}

    Tick Step(double Trigger, double Start, double End, Reading Value = {4096, Reason::None})
    {
        const auto State = Window.ObserveTick(Trigger);
        if (State == Tick::Measure)
        {
            int ReadsThisTick = 0;
            Window.SampleTick(Trigger, [&]
            {
                ++ClockReads;
                return ReadsThisTick++ == 0 ? Start : End;
            }, [&]
            {
                ++Queries;
                return Value;
            });
        }
        return State;
    }
};

void DurationValidation()
{
    assert(Schedule::SupportsDuration(1));
    assert(Schedule::SupportsDuration(30));
    assert(Schedule::SupportsDuration(60));
    assert(Schedule::SupportsDuration(600));
    for (double Bad : {0.0, -1.0, 30.5, 600.1, 601.0, MissingTime, std::numeric_limits<double>::infinity()})
        assert(!Schedule::SupportsDuration(Bad));
}

void FirstTickAndHalfOpenSlots()
{
    ReplayFixture Run(2);
    assert(Run.Step(0, 0.0002, 0.0003) == Tick::Measure);
    Run.Step(0.5, MissingTime, MissingTime);
    Run.Step(std::nextafter(1.0, 0.0), MissingTime, MissingTime);
    Run.Step(1, 1, 1);
    Run.Step(std::nextafter(2.0, 0.0), MissingTime, MissingTime);
    assert(Run.Step(2, MissingTime, MissingTime) == Tick::Finished);
    assert(Run.ClockReads == 4 && Run.Queries == 2);
    assert(Run.Window.ObservedDuration() == 2);
    const auto& Rows = Run.Window.Samples();
    assert(Rows[0].Trigger == 0 && Rows[0].ReadStart == 0.0002 && Rows[0].ReadEnd == 0.0003);
    assert(Rows[1].Trigger == 1 && Rows[1].ReadStart == 1 && Rows[1].ReadEnd == 1);
    assert(Rows[0].Bytes == 4096 && Rows[1].Bytes == 4096);
    assert(Rows[0].Failure == Reason::None && Rows[1].Failure == Reason::None);
}

void SkippedSecondsStayMissing()
{
    ReplayFixture Run(4);
    Run.Step(0, 0, 0);
    Run.Step(3.25, 3.2501, 3.2502);
    assert(Run.Step(4.017, MissingTime, MissingTime) == Tick::Finished);
    assert(Run.Queries == 2 && Run.Window.Samples().size() == 4);
    for (int Slot : {1, 2})
    {
        const auto& Row = Run.Window.Samples()[Slot];
        assert(Row.Failure == Reason::MissingTick && Row.Bytes == 0);
        assert(std::isnan(Row.Trigger) && std::isnan(Row.ReadStart) && std::isnan(Row.ReadEnd));
    }
}

void NativeFailuresAndByteBounds()
{
    ReplayFixture Run(6);
    Run.Step(0, 0, 0, {0, Reason::QueryFailed});
    Run.Step(0.5, 0.5, 0.5);
    Run.Step(1, 1, 1, {0, Reason::ShortResult});
    Run.Step(2, 2, 2, {0, Reason::Unavailable});
    Run.Step(3, 3, 3, {0, Reason::None});
    Run.Step(4, 4, 4, {MaxBytes + 1, Reason::None});
    Run.Step(5, 5, 5, {MaxBytes, Reason::None});
    const auto& Rows = Run.Window.Samples();
    assert(Run.Queries == 6);
    assert(Rows[0].Failure == Reason::QueryFailed && Rows[0].Bytes == 0);
    assert(Rows[1].Failure == Reason::ShortResult && Rows[1].Bytes == 0);
    assert(Rows[2].Failure == Reason::Unavailable && Rows[2].Bytes == 0);
    assert(Rows[3].Failure == Reason::InvalidValue && Rows[3].Bytes == 0);
    assert(Rows[4].Failure == Reason::InvalidValue && Rows[4].Bytes == 0);
    assert(Rows[5].Failure == Reason::None && Rows[5].Bytes == MaxBytes);
}

void ReadCrossesSlotOrReplayEnd()
{
    ReplayFixture Run(3);
    Run.Step(0, 0.9998, 1.0);
    Run.Step(1.8, 2.0, MissingTime);
    Run.Step(2.9, 2.999, 3.001);
    assert(Run.Step(3.020, MissingTime, MissingTime) == Tick::Finished);
    const auto& Rows = Run.Window.Samples();
    assert(Run.Queries == 2 && Run.ClockReads == 5);
    for (const auto& Row : Rows)
        assert(Row.Failure == Reason::CrossedBoundary && Row.Bytes == 0);
    assert(Rows[0].ReadEnd == 1);
    assert(Rows[1].ReadStart == 2 && std::isnan(Rows[1].ReadEnd));
    assert(Rows[2].ReadEnd == 3.001);
}

void InvalidReadClocks()
{
    ReplayFixture Run(4);
    Run.Step(0.1, MissingTime, MissingTime);
    Run.Step(1.1, 1.0, MissingTime);
    Run.Step(2.1, 2.2, 2.15);
    Run.Step(3.1, 3.2, MissingTime);
    const auto& Rows = Run.Window.Samples();
    assert(Run.Queries == 2 && Run.ClockReads == 6);
    for (const auto& Row : Rows)
        assert(Row.Failure == Reason::InvalidClock && Row.Bytes == 0);
    assert(Rows[1].ReadStart == 1.0 && std::isnan(Rows[1].ReadEnd));
    assert(Rows[2].ReadStart == 2.2 && Rows[2].ReadEnd == 2.15);
    assert(Rows[3].ReadStart == 3.2 && std::isnan(Rows[3].ReadEnd));
}

void InvalidTriggerPoisonsDuplicateSlot()
{
    ReplayFixture Run(2);
    Run.Step(0, 0.01, 0.02);
    Run.Step(0.80, MissingTime, MissingTime);
    assert(Run.Step(0.79, MissingTime, MissingTime) == Tick::InvalidClock);
    const auto& Row = Run.Window.Samples()[0];
    assert(Row.Trigger == 0 && Row.ReadStart == 0.01 && Row.ReadEnd == 0.02);
    assert(Row.Failure == Reason::InvalidClock && Row.Bytes == 0 && Run.Queries == 1);

    ReplayFixture Overlap(2);
    Overlap.Step(0, 0.01, 0.02);
    assert(Overlap.Step(0.015, MissingTime, MissingTime) == Tick::InvalidClock);
    assert(Overlap.Window.Samples()[0].Failure == Reason::InvalidClock);

    ReplayFixture Nonfinite(2);
    assert(Nonfinite.Step(MissingTime, MissingTime, MissingTime) == Tick::InvalidClock);
    assert(Nonfinite.Window.Samples()[0].Failure == Reason::InvalidClock && Nonfinite.Queries == 0);
    assert(std::isnan(Nonfinite.Window.Samples()[0].Trigger));
    assert(std::isnan(Nonfinite.Window.ObservedDuration()));
}

void FirstExcludedTolerance()
{
    const double Limit = 30 + 0.050;
    ReplayFixture OnTime(30);
    assert(OnTime.Step(Limit, MissingTime, MissingTime) == Tick::Finished);
    OnTime.Step(31, MissingTime, MissingTime);
    assert(OnTime.Window.ObservedDuration() == Limit && OnTime.Queries == 0);

    ReplayFixture Late(30);
    const double Missed = std::nextafter(Limit, std::numeric_limits<double>::infinity());
    assert(Late.Step(Missed, MissingTime, MissingTime) == Tick::FinishedLate);
    assert(Late.Window.ObservedDuration() == Missed && Late.Queries == 0);
}

void InterruptedWithoutExcludedTick()
{
    ReplayFixture Run(30);
    Run.Step(0, 0, 0);
    Run.Step(1.01, 1.01, 1.01);
    assert(std::isnan(Run.Window.ObservedDuration()) && Run.Queries == 2);
    assert(Run.Window.Samples().back().Failure == Reason::MissingTick);
}

void DriftDoesNotMoveTheSlots()
{
    ReplayFixture Run(60);
    for (int TickIndex = 0; ; ++TickIndex)
    {
        const double Time = TickIndex / 30.03;
        if (Run.Step(Time, Time + 0.00001, Time + 0.00002) == Tick::Finished)
            break;
        assert(Time < 60);
    }
    assert(Run.Queries == 60 && Run.ClockReads == 120);
    for (int Slot = 0; Slot < 60; ++Slot)
    {
        const auto& Row = Run.Window.Samples()[Slot];
        assert(Row.Failure == Reason::None);
        assert(Row.Trigger >= Slot && Row.Trigger - Slot <= 1 / 30.03);
    }
}
}

int main()
{
    DurationValidation();
    FirstTickAndHalfOpenSlots();
    SkippedSecondsStayMissing();
    NativeFailuresAndByteBounds();
    ReadCrossesSlotOrReplayEnd();
    InvalidReadClocks();
    InvalidTriggerPoisonsDuplicateSlot();
    FirstExcludedTolerance();
    InterruptedWithoutExcludedTick();
    DriftDoesNotMoveTheSlots();
    std::puts("10 footprint schedule cases passed");
}
