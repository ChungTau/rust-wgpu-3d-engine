#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace BenchFootprint
{
enum class ThermalState : std::uint8_t
{
    Unavailable = 0,
    Critical = 1 << 0,
    Fair = 1 << 1,
    Nominal = 1 << 2,
    Serious = 1 << 3
};

struct ThermalReport
{
    bool Observed = false;
    std::uint8_t States = 0;
};

class ThermalWindow
{
public:
    explicit ThermalWindow(int Seconds) : Duration(Seconds) {}

    template <typename Clock, typename Read>
    void Establish(bool ObserverAvailable, Clock ReadClock, Read ReadState)
    {
        Valid = Valid && !Established && ObserverAvailable;
        Established = true;
        Capture(0, 1, ReadClock, ReadState);
    }

    template <typename Clock, typename Read>
    void Sample(double Elapsed, Clock ReadClock, Read ReadState)
    {
        if (!Active)
            return;
        if (!std::isfinite(Elapsed) || Elapsed < LastTick || Elapsed >= Duration)
        {
            Valid = false;
            return;
        }
        LastTick = Elapsed;
        const int Slot = static_cast<int>(Elapsed);
        if (Slot <= LastSlot)
            return;
        Valid = Valid && Slot == LastSlot + 1;
        LastSlot = Slot;
        Capture(Elapsed, Slot + 1, ReadClock, ReadState);
    }

    template <typename Read>
    void Changed(Read ReadState)
    {
        if (Active)
        {
            SawChange = true;
            Observe(ReadState());
        }
    }

    template <typename Clock, typename Read>
    ThermalReport Close(bool Completed, double Elapsed, Clock ReadClock, Read ReadState)
    {
        if (!Active)
            return {};
        if (Completed)
        {
            const double Deadline = Duration + 0.050;
            Valid = Valid && std::isfinite(Elapsed) && Elapsed >= Duration && Elapsed <= Deadline;
            Capture(Elapsed, std::numeric_limits<double>::infinity(), ReadClock, ReadState);
            Valid = Valid && LastRead <= Deadline;
        }
        Active = false;
        // A notification whose state has already reverted cannot establish stability.
        const bool AccountedForChange = !SawChange || (States & (States - 1)) != 0;
        return {Completed && Established && Valid && LastSlot + 1 == Duration && AccountedForChange, States};
    }

private:
    template <typename Clock, typename Read>
    void Capture(double Earliest, double Upper, Clock ReadClock, Read ReadState)
    {
        const double Start = ReadClock();
        Observe(ReadState());
        const double End = ReadClock();
        Valid = Valid && std::isfinite(Start) && std::isfinite(End) && Start >= Earliest
            && Start >= LastRead && End >= Start && End < Upper;
        LastRead = End;
    }

    void Observe(ThermalState State)
    {
        if (State == ThermalState::Unavailable)
            Valid = false;
        else
            States |= static_cast<std::uint8_t>(State);
    }

    int Duration;
    int LastSlot = -1;
    double LastTick = 0;
    double LastRead = 0;
    std::uint8_t States = 0;
    bool Active = true;
    bool Valid = true;
    bool Established = false;
    bool SawChange = false;
};
}
