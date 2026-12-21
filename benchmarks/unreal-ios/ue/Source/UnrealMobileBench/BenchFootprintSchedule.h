#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace BenchFootprint
{
enum class Reason
{
    None,
    MissingTick,
    QueryFailed,
    ShortResult,
    InvalidValue,
    CrossedBoundary,
    InvalidClock,
    Unavailable
};

struct Reading
{
    std::uint64_t Bytes = 0;
    Reason Failure = Reason::Unavailable;
};

inline constexpr double MissingTime = std::numeric_limits<double>::quiet_NaN();
inline constexpr std::uint64_t MaxBytes = 32ULL * 1024 * 1024 * 1024;

struct Sample
{
    double Trigger = MissingTime;
    double ReadStart = MissingTime;
    double ReadEnd = MissingTime;
    std::uint64_t Bytes = 0;
    Reason Failure = Reason::MissingTick;
};

enum class Tick
{
    Measure,
    Finished,
    FinishedLate,
    InvalidClock
};

class Schedule
{
public:
    static bool SupportsDuration(double Seconds)
    {
        return std::isfinite(Seconds) && Seconds >= 1 && Seconds <= 600 && std::floor(Seconds) == Seconds;
    }

    explicit Schedule(int Seconds) : Slots(Seconds) {}

    int Duration() const { return static_cast<int>(Slots.size()); }
    double ObservedDuration() const { return FirstExcluded; }
    const std::vector<Sample>& Samples() const { return Slots; }

    Tick ObserveTick(double Elapsed)
    {
        if (std::isfinite(Elapsed) && Elapsed >= Duration() && !std::isfinite(FirstExcluded))
            FirstExcluded = Elapsed;
        if (!AdvanceClock(Elapsed))
        {
            Sample& Row = Slots[LastSlot >= 0 ? LastSlot : 0];
            Row.Bytes = 0;
            Row.Failure = Reason::InvalidClock;
            return Tick::InvalidClock;
        }
        if (Elapsed >= Duration())
            return FirstExcluded <= Duration() + 0.050 ? Tick::Finished : Tick::FinishedLate;
        return Tick::Measure;
    }

    // Called after replaying the pose for a tick accepted by ObserveTick.
    template <typename Clock, typename Read>
    void SampleTick(double Elapsed, Clock&& ReadClock, Read&& ReadFootprint)
    {
        const int Slot = static_cast<int>(Elapsed);
        if (Slot <= LastSlot)
            return;
        LastSlot = Slot;

        Sample& Row = Slots[Slot];
        Row.Trigger = Elapsed;
        Row.ReadStart = ReadClock();
        if (!AdvanceClock(Row.ReadStart))
            Row.Failure = Reason::InvalidClock;
        else if (Row.ReadStart >= Slot + 1)
            Row.Failure = Reason::CrossedBoundary;
        else
        {
            const Reading Value = ReadFootprint();
            Row.ReadEnd = ReadClock();
            if (!AdvanceClock(Row.ReadEnd))
                Row.Failure = Reason::InvalidClock;
            else if (Row.ReadEnd >= Slot + 1)
                Row.Failure = Reason::CrossedBoundary;
            else if (Value.Failure != Reason::None)
                Row.Failure = Value.Failure;
            else if (Value.Bytes == 0 || Value.Bytes > MaxBytes)
                Row.Failure = Reason::InvalidValue;
            else
            {
                Row.Bytes = Value.Bytes;
                Row.Failure = Reason::None;
            }
        }
    }

private:
    bool AdvanceClock(double Elapsed)
    {
        if (!std::isfinite(Elapsed) || Elapsed < LastClock)
            return false;
        LastClock = Elapsed;
        return true;
    }

    std::vector<Sample> Slots;
    int LastSlot = -1;
    double LastClock = 0;
    double FirstExcluded = MissingTime;
};
}
