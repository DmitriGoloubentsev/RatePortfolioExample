#pragma once
// Swap pricing — computes NPV from two curves.
// Calls curve.discount(t) — no knowledge of registries or AADC.

#include "curves.hpp"

struct SwapTrade {
    double startTime;
    double maturityTime;
    double fixedRate;
    double notional;
    int    tradeId;
};

// Price a receiver swap: NPV = fixed_leg_PV - float_leg_PV
inline idouble priceSwap(const SwapTrade& trade,
                         const SimpleCurve& baseCurve,
                         const SimpleCurve& spreadCurve)
{
    idouble fixedPV = 0.0;
    idouble floatPV = 0.0;

    // Fixed leg — annual payments
    int startYear = static_cast<int>(std::ceil(trade.startTime));
    int endYear   = static_cast<int>(trade.maturityTime);
    for (int y = startYear; y <= endYear; ++y) {
        double t = static_cast<double>(y);
        if (t <= trade.startTime) continue;
        double prevT = (t - 1.0 < trade.startTime) ? trade.startTime : t - 1.0;
        double yearFrac = t - prevT;
        fixedPV = fixedPV + trade.notional * trade.fixedRate * yearFrac * baseCurve.discount(t);
    }

    // Float leg — semi-annual payments
    double dt = 0.5;
    double t = trade.startTime + dt;
    while (t <= trade.maturityTime + 1e-9) {
        double prevT = t - dt;
        idouble fwd = (spreadCurve.discount(prevT) / spreadCurve.discount(t) - 1.0) / dt;
        floatPV = floatPV + trade.notional * fwd * dt * baseCurve.discount(t);
        t += dt;
    }

    return fixedPV - floatPV;
}
