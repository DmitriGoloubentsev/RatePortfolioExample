# AADC Split Kernel Rate Portfolio Demo

Demonstrates how to split pricing and risk into a **curve construction kernel** and **per-trade pricing kernels** for efficient AADC execution.

## What it shows

- **Curve kernel** (recorded once): market rates → LM curve fitting → discount factors
- **Trade kernels** (one per trade): discount factors → swap NPV
- **Chained adjoint**: trade reverse gives DF sensitivities, curve reverse maps those to market rate sensitivities
- **DFRegistry**: auto-collects discount factors from `curve.discount(t)` calls with dedup — same pattern as `AADCKernelInputOutputRegistry` in QuantLib AADC integration

## Flow

```
1. Record trade kernels
   For each trade:
     - Clear registry, start recording
     - priceSwap() calls discount(t) which calls registry.getOrCreate()
       → registers (curveId, t) and markAsInput() on the fly
     - markAsOutput(NPV)
     - Save curveIds, times, dfArgs per trade

2. Record curve kernel
   - Collect all unique (curveId, t) from all trades
   - Mark market rates as inputs
   - Fit base curve via LM (LevenbergMarquardtBlock on tape)
   - Fit spread curve via LM
   - Evaluate DFs at requested dates, markAsOutput() each

3. Execute
   - Curve forward: market rates → DFs (LM solver runs internally)
   - Trade forward: DFs → NPVs
   - Trade reverse: d(NPV)/d(DFs) per trade
   - Curve reverse with per-trade DF adjoint → trade-level market rate risk
   - Curve reverse with accumulated DF adjoint → portfolio-level market rate risk

4. Validate
   - Pure C++ finite differences (no AADC): bump each rate, refit curves, reprice
   - AADC kernel NPVs match pure C++ exactly (diff=0)
   - Trade-level and portfolio-level sensitivities match FD
   - Sum of trade sensitivities = portfolio sensitivities
```

## Files

```
src/
  df_registry.hpp    — DFRegistry: dedup by (curveId, time), markAsInput on first hit
  curves.hpp         — SimpleCurve + LM fitting via AADCEigen::LevenbergMarquardt
  swap_pricing.hpp   — Vanilla swap NPV from two discount curves
  portfolio.hpp      — Deterministic trade generation
  main.cpp           — Orchestration: record, execute, validate
CMakeLists.txt
```

## Market setup

- **EUR-OIS** (base curve): 5 deposits + 5 swaps = 10 market quotes, piecewise-linear zero rates fitted via LM
- **EUR-6M** (spread curve): 5 basis spreads on top of EUR-OIS, fitted via LM
- **Portfolio**: 10 vanilla interest rate swaps with random start/maturity/fixed rate
- Total: 15 market inputs → 224 unique discount factors → 10 trade NPVs → 15 market rate sensitivities

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
LD_LIBRARY_PATH=AADC-Demo/aadc/lib ./build/rate_portfolio_demo
```

Requires: AADC SDK (in `AADC-Demo/`), Eigen3, AVX2 (Haswell+).

## Key design points

**Why split kernels?** Curve construction is expensive (LM solver) but shared across all trades. Recording it once and replaying with different market rates avoids redundant work. Each trade kernel is small (just cashflow arithmetic), so adjoint execution is optimal.

**Why DFRegistry?** Trades call `curve.discount(t)` naturally. The registry intercepts these calls, deduplicates by `(curveId, t)`, and marks each as an AADC input — all on the fly during a single `priceSwap()` call. No pre-scanning, no double pricing. Same pattern as `AADCKernelInputOutputRegistry` in QL/ORE AADC integration.

**Why per-trade curve reverse?** Setting one trade's DF adjoints and running curve reverse gives that trade's market rate sensitivities. This is optional — for portfolio risk only, a single curve reverse with accumulated DF adjoints suffices. Both are validated.
