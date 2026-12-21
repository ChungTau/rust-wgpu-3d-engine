#include "../Source/UnrealMobileBench/BenchFootprintThermal.h"

#include <cassert>
#include <cstdio>
#include <initializer_list>

namespace
{
using namespace BenchFootprint;

auto Nominal() { return ThermalState::Nominal; }
auto Unavailable() { return ThermalState::Unavailable; }

template <typename Read = decltype(&Nominal)>
ThermalWindow Open(int Duration = 2, bool Observer = true, Read ReadState = Nominal)
{
    ThermalWindow Window(Duration);
    Window.Establish(Observer, [] { return 0.0001; }, ReadState);
    return Window;
}

void Sample(ThermalWindow& Window, double Tick, double At)
{
    Window.Sample(Tick, [At] { return At; }, Nominal);
}

ThermalReport Finish(ThermalWindow& Window, double End = 2.010)
{
    return Window.Close(true, End, [End] { return End + 0.0001; }, Nominal);
}

using Mask = std::uint8_t;
Mask State(ThermalState Value) { return static_cast<Mask>(Value); }

void CompleteWindow()
{
    auto Window = Open(30);
    for (int Slot = 0; Slot < 30; ++Slot)
    {
        Sample(Window, Slot == 0 ? 0 : Slot + 0.013, Slot + 0.015);
        Window.Sample(Slot + 0.25, [] { assert(false); return 0.0; },
            [] { assert(false); return ThermalState::Unavailable; });
    }
    const auto Report = Finish(Window, 30.036);
    assert(Report.Observed && Report.States == State(ThermalState::Nominal));
}

void TransientChange()
{
    auto Window = Open();
    Sample(Window, 0, 0.01);
    Window.Changed([] { return ThermalState::Fair; });
    Window.Changed([] { return ThermalState::Serious; });
    Window.Changed([] { return ThermalState::Fair; });
    Window.Changed(Nominal);
    Sample(Window, 1.010, 1.011);
    const auto Report = Finish(Window);
    assert(Report.Observed);
    assert(Report.States == (State(ThermalState::Nominal) | State(ThermalState::Fair) | State(ThermalState::Serious)));

    auto Reverted = Open();
    Sample(Reverted, 0, 0.01);
    Reverted.Changed(Nominal);
    Sample(Reverted, 1, 1.001);
    assert(!Finish(Reverted).Observed);
}

void UnavailableSource()
{
    for (auto Window : {Open(2, false), Open(2, true, Unavailable)})
    {
        Sample(Window, 0, 0.001);
        Sample(Window, 1, 1.001);
        assert(!Finish(Window).Observed);
    }
}

void MissingOrLateTiming()
{
    auto CrossedSlot = Open();
    Sample(CrossedSlot, 0, 0.001);
    Sample(CrossedSlot, 1, 2);
    assert(!Finish(CrossedSlot).Observed);

    auto Missing = Open(3);
    Sample(Missing, 0, 0.001);
    Sample(Missing, 2, 2.001);
    assert(!Finish(Missing, 3).Observed);

    auto EarlyRead = Open();
    Sample(EarlyRead, 0, 0.001);
    Sample(EarlyRead, 1, 1.001);
    assert(!EarlyRead.Close(true, 2.010, [] { return 2.009; }, Nominal).Observed);

    auto LateEnd = Open();
    Sample(LateEnd, 0, 0.001);
    Sample(LateEnd, 1, 1.001);
    assert(!Finish(LateEnd, 2.051).Observed);
}

void ClosingReadDeadline()
{
    const double Deadline = 30.050;
    struct Timing
    {
        double Start;
        double End;
        bool Observed;
    };
    for (const auto& Case : {
        Timing{90.0, 90.0, false},
        Timing{30.020, std::nextafter(Deadline, std::numeric_limits<double>::infinity()), false},
        Timing{30.020, Deadline, true},
        Timing{30.020, 30.019, false},
        Timing{std::numeric_limits<double>::quiet_NaN(), 30.020, false},
        Timing{30.020, std::numeric_limits<double>::infinity(), false},
    })
    {
        auto Window = Open(30);
        for (int Slot = 0; Slot < 30; ++Slot)
            Sample(Window, Slot, Slot + 0.0002);
        const double Times[] = {Case.Start, Case.End};
        int ReadCount = 0;
        const auto Report = Window.Close(true, 30.010, [&] {
            assert(ReadCount < 2);
            return Times[ReadCount++];
        }, [] { return ThermalState::Fair; });
        assert(ReadCount == 2);
        assert(Report.Observed == Case.Observed);
        assert(Report.States == (State(ThermalState::Fair) | State(ThermalState::Nominal)));
    }
}

void InterruptedWindow()
{
    auto Window = Open();
    Sample(Window, 0, 0.001);
    Window.Changed([] { return ThermalState::Critical; });
    const auto Report = Window.Close(false, 1, [] { assert(false); return 0.0; },
        [] { assert(false); return ThermalState::Unavailable; });
    assert(!Report.Observed);
    assert(Report.States == (State(ThermalState::Critical) | State(ThermalState::Nominal)));
    Window.Changed([] { assert(false); return ThermalState::Fair; });
    assert(Finish(Window).States == 0);
    auto Next = Open();
    assert(Finish(Next).States == State(ThermalState::Nominal));
}
}

int main()
{
    CompleteWindow();
    TransientChange();
    UnavailableSource();
    MissingOrLateTiming();
    ClosingReadDeadline();
    InterruptedWindow();
    std::puts("6 footprint thermal tests passed");
}
