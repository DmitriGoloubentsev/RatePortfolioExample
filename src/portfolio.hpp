#pragma once
// Portfolio generation — deterministic pseudo-random swaps for demo.

#include <vector>
#include <cmath>
#include "swap_pricing.hpp"

inline std::vector<SwapTrade> generatePortfolio(int numTrades, unsigned seed = 42) {
    std::vector<SwapTrade> trades;
    // Simple LCG for reproducibility (no <random> needed)
    unsigned state = seed;
    auto nextRand = [&]() -> double {
        state = state * 1103515245u + 12345u;
        return static_cast<double>((state >> 16) & 0x7FFF) / 32767.0;
    };

    for (int i = 0; i < numTrades; ++i) {
        SwapTrade t;
        t.tradeId      = i;
        t.startTime    = nextRand() * 3.0;                    // 0 to 3Y
        t.maturityTime = t.startTime + 2.0 + nextRand() * 8.0; // +2 to +10Y
        t.fixedRate    = 0.03 + (nextRand() - 0.5) * 0.02;   // 2% to 4%
        t.notional     = 1000000.0;
        trades.push_back(t);
    }
    return trades;
}
