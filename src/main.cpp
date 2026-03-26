// ==========================================================================
// AADC Split Kernel Rate Portfolio Demo
//
// Flow:
//   1. Record trade kernels (DFs as inputs -> NPV)
//      Each trade discovers its own DFs via discount() calls.
//   2. Record curve kernel (market rates -> all DFs from all trades)
//   3. Execute: curve forward -> trade forward/reverse -> curve reverse
// ==========================================================================

#include <iostream>
#include <iomanip>
#include <vector>
#include <memory>
#include <cmath>

#define AADC_ALLOW_TO_PASSIVE_BOOL

#include "aadc/idouble.h"
#include "aadc/aadc.h"
#include "aadc/aadc_std_type_traits.h"
#include "aadc/computeblocks/KernelRunner.hpp"
#include "aadc/computeblocks/LevenbergMarquardtBlock.hpp"

#include "df_registry.hpp"
#include "curves.hpp"
#include "swap_pricing.hpp"
#include "portfolio.hpp"

using mmType = __m256d;

// ---------------------------------------------------------------------------
// Market data
// ---------------------------------------------------------------------------

struct MarketData {
    std::vector<double> basePillarTimes;
    std::vector<CurveFittingFunctor::Instrument> baseInstruments;
    std::vector<double> spreadPillarTimes;
    std::vector<SpreadFittingFunctor::SpreadInstrument> spreadInstruments;
    std::vector<idouble> allRates;
    std::vector<std::string> rateNames;
};

MarketData buildMarketData() {
    MarketData md;
    md.allRates.reserve(20);

    double depositMat[] = {1.0/12, 3.0/12, 6.0/12, 9.0/12, 1.0};
    double depositRate[] = {0.035, 0.036, 0.037, 0.038, 0.039};
    double swapMat[] = {2.0, 5.0, 10.0, 15.0, 20.0};
    double swapRate[] = {0.040, 0.042, 0.044, 0.045, 0.046};

    for (int i = 0; i < 5; ++i) {
        md.basePillarTimes.push_back(depositMat[i]);
        size_t idx = md.allRates.size();
        md.allRates.push_back(depositRate[i]);
        md.rateNames.push_back("EUR-OIS Dep " + std::to_string(i));
        md.baseInstruments.push_back({depositMat[i], idx, false});
    }
    for (int i = 0; i < 5; ++i) {
        md.basePillarTimes.push_back(swapMat[i]);
        size_t idx = md.allRates.size();
        md.allRates.push_back(swapRate[i]);
        md.rateNames.push_back("EUR-OIS Swap " + std::to_string(i));
        md.baseInstruments.push_back({swapMat[i], idx, true});
    }

    double spreadMat[] = {1.0, 3.0, 5.0, 10.0, 15.0};
    double spreadVal[] = {0.0015, 0.0020, 0.0025, 0.0030, 0.0035};

    for (int i = 0; i < 5; ++i) {
        md.spreadPillarTimes.push_back(spreadMat[i]);
        size_t idx = md.allRates.size();
        md.allRates.push_back(spreadVal[i]);
        md.rateNames.push_back("EUR-6M Spread " + std::to_string(i));
        md.spreadInstruments.push_back({spreadMat[i], idx});
    }

    return md;
}

int main() {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "============================================================\n";
    std::cout << "  AADC Split Kernel Rate Portfolio Demo\n";
    std::cout << "============================================================\n\n";

    auto md = buildMarketData();
    std::cout << "Market data: " << md.allRates.size() << " inputs\n";
    for (size_t i = 0; i < md.allRates.size(); ++i)
        std::cout << "  [" << i << "] " << md.rateNames[i]
                  << " = " << AAD_PASSIVE(md.allRates[i]) * 100.0 << "%\n";

    auto trades = generatePortfolio(10);
    std::cout << "\nPortfolio: " << trades.size() << " swaps\n";
    for (const auto& t : trades)
        std::cout << "  Trade " << t.tradeId
                  << ": start=" << t.startTime
                  << " mat=" << t.maturityTime
                  << " fixed=" << t.fixedRate * 100.0 << "%\n";

    // =====================================================================
    // PHASE 1: Record trade pricing kernels
    // =====================================================================
    std::cout << "\n--- Phase 1: Record trade pricing kernels ---\n";

    struct TradeKernelData {
        std::shared_ptr<aadc::AADCFunctions<mmType>> kernel;
        aadc::AADCResult npvResult;
        // This trade's DF interface
        std::vector<std::string>          curveIds;
        std::vector<double>               times;
        std::vector<aadc::AADCArgument>   dfArgs;
    };
    std::vector<TradeKernelData> tradeKernels(trades.size());

    DFRegistry reg;
    SimpleCurve baseCurve, spreadCurve;
    baseCurve.setRegistry(&reg, "EUR-OIS");
    spreadCurve.setRegistry(&reg, "EUR-6M");

    for (size_t ti = 0; ti < trades.size(); ++ti) {
        auto& tkd = tradeKernels[ti];
        tkd.kernel = std::make_shared<aadc::AADCFunctions<mmType>>();

        reg.clear();
        tkd.kernel->startRecording();

        // priceSwap calls discount() -> getOrCreate() -> markAsInput on the fly
        idouble npv = priceSwap(trades[ti], baseCurve, spreadCurve);
        tkd.npvResult = npv.markAsOutput();

        tkd.kernel->stopRecording();

        tkd.curveIds = reg.curveIds;
        tkd.times = reg.times;
        tkd.dfArgs = reg.arguments;

        std::cout << "  Trade " << ti << ": " << tkd.times.size() << " DFs\n";
    }

    // =====================================================================
    // PHASE 2: Record curve construction kernel
    //
    // Collect all unique (curveId, time) from all trades.
    // Fit curves, evaluate DFs, mark as outputs.
    // =====================================================================
    std::cout << "\n--- Phase 2: Record curve construction kernel ---\n";

    // Build combined registry from all trades
    DFRegistry curveReg;
    // Map: (tradeIndex, localDfIndex) -> curveReg index
    std::vector<std::vector<size_t>> tradeToGlobal(trades.size());

    for (size_t ti = 0; ti < trades.size(); ++ti) {
        auto& tkd = tradeKernels[ti];
        tradeToGlobal[ti].resize(tkd.times.size());
        for (size_t j = 0; j < tkd.times.size(); ++j) {
            curveReg.getOrCreate(tkd.curveIds[j], tkd.times[j]);
            auto key = std::make_pair(tkd.curveIds[j], tkd.times[j]);
            tradeToGlobal[ti][j] = curveReg.index[key];
        }
    }
    std::cout << "  Combined: " << curveReg.size() << " unique DFs\n";

    auto curveKernel = std::make_shared<aadc::AADCFunctions<mmType>>();
    curveKernel->startRecording();

    std::vector<aadc::AADCArgument> marketRateArgs(md.allRates.size());
    for (size_t i = 0; i < md.allRates.size(); ++i)
        marketRateArgs[i] = md.allRates[i].markAsInput();
    std::cout << "  Marked " << marketRateArgs.size() << " market rates as inputs\n";

    std::cout << "  Fitting base curve (EUR-OIS)...\n";
    SimpleCurve fittedBase = fitBaseCurve(
        md.basePillarTimes, md.baseInstruments, md.allRates, 0.04);

    std::cout << "  Fitting spread curve (EUR-6M)...\n";
    SimpleCurve fittedSpread = fitSpreadCurve(
        md.spreadPillarTimes, md.spreadInstruments, fittedBase, md.allRates, 0.001);

    curveReg.results.resize(curveReg.size());
    for (size_t i = 0; i < curveReg.size(); ++i) {
        const SimpleCurve& c = (curveReg.curveIds[i] == "EUR-OIS")
                               ? fittedBase : fittedSpread;
        idouble df = c.discount(curveReg.times[i]);
        curveReg.results[i] = df.markAsOutput();
        curveReg.values[i] = AAD_PASSIVE(df);
    }
    curveKernel->stopRecording();
    std::cout << "  Curve kernel recorded.\n";

    // =====================================================================
    // PHASE 3: Execute
    // =====================================================================
    std::cout << "\n--- Phase 3: Execute kernels ---\n";
    const int L = 0;
    size_t nRates = md.allRates.size();
    size_t nDFs = curveReg.size();
    size_t nTrades = trades.size();

    // 3a: Curve forward
    std::cout << "  Curve kernel forward...\n";
    aadc::KernelRunner curveRunner(curveKernel, curveKernel->createWorkSpace());
    for (size_t i = 0; i < nRates; ++i)
        curveRunner.ws->setVal(marketRateArgs[i], AAD_PASSIVE(md.allRates[i]));
    curveRunner.forward();

    std::vector<double> dfValues(nDFs);
    for (size_t i = 0; i < nDFs; ++i)
        dfValues[i] = curveRunner.ws->valp(curveReg.results[i])[L];
    std::cout << "  Produced " << nDFs << " DFs. Sample:\n";
    for (size_t i = 0; i < std::min(nDFs, size_t(8)); ++i)
        std::cout << "    " << curveReg.curveIds[i] << " t=" << curveReg.times[i]
                  << " df=" << dfValues[i] << "\n";
    if (nDFs > 8) std::cout << "    ...\n";

    // 3b: Trade forward + reverse → DF sensitivities per trade
    std::cout << "  Trade kernels forward + reverse...\n";
    std::vector<double> tradeNPVs(nTrades);
    std::vector<std::vector<double>> tradeDfAdj(nTrades);  // per-trade DF adjoints
    std::vector<double> portfolioDfAdj(nDFs, 0.0);

    for (size_t ti = 0; ti < nTrades; ++ti) {
        auto& tkd = tradeKernels[ti];
        auto& g = tradeToGlobal[ti];
        aadc::KernelRunner tr(tkd.kernel, tkd.kernel->createWorkSpace());

        for (size_t j = 0; j < g.size(); ++j)
            tr.ws->setVal(tkd.dfArgs[j], dfValues[g[j]]);

        tr.forward();
        tradeNPVs[ti] = tr.ws->valp(tkd.npvResult)[L];

        tr.ws->setDiff(tkd.npvResult, 1.0);
        tr.reverse();

        tradeDfAdj[ti].resize(g.size());
        for (size_t j = 0; j < g.size(); ++j) {
            tradeDfAdj[ti][j] = tr.ws->diffp(tkd.dfArgs[j])[L];
            portfolioDfAdj[g[j]] += tradeDfAdj[ti][j];
        }
    }

    // 3c: Trade-level market rate sensitivities via curve kernel reverse
    //     For each trade: set only that trade's DF adjoints, zero all others.
    std::cout << "  Trade-level market rate sensitivities...\n";
    std::vector<std::vector<double>> tradeMarketSens(nTrades, std::vector<double>(nRates, 0.0));

    for (size_t ti = 0; ti < nTrades; ++ti) {
        auto& g = tradeToGlobal[ti];

        // Zero all DF output adjoints
        for (size_t i = 0; i < nDFs; ++i)
            curveRunner.ws->diffp(curveReg.results[i])[L] = 0.0;

        // Set this trade's DF adjoints
        for (size_t j = 0; j < g.size(); ++j)
            curveRunner.ws->diffp(curveReg.results[g[j]])[L] = tradeDfAdj[ti][j];

        curveRunner.reverse();

        for (size_t i = 0; i < nRates; ++i)
            tradeMarketSens[ti][i] = curveRunner.ws->diffp(marketRateArgs[i])[L];
    }

    // 3d: Portfolio-level market rate sensitivities
    std::cout << "  Portfolio-level market rate sensitivities...\n";
    for (size_t i = 0; i < nDFs; ++i)
        curveRunner.ws->diffp(curveReg.results[i])[L] = portfolioDfAdj[i];
    curveRunner.reverse();

    std::vector<double> portfolioSens(nRates);
    for (size_t i = 0; i < nRates; ++i)
        portfolioSens[i] = curveRunner.ws->diffp(marketRateArgs[i])[L];

    // =====================================================================
    // Results
    // =====================================================================
    std::cout << "\n============================================================\n";
    std::cout << "  Results\n";
    std::cout << "============================================================\n\n";

    // Pure C++ baseline: fit curves + price without AADC
    std::vector<double> baseRates(nRates);
    for (size_t i = 0; i < nRates; ++i)
        baseRates[i] = AAD_PASSIVE(md.allRates[i]);
    std::vector<idouble> pureRates(baseRates.begin(), baseRates.end());

    std::cout << "Pure C++ curve fit (no AADC):\n";
    SimpleCurve pureBase = fitBaseCurve(md.basePillarTimes, md.baseInstruments, pureRates, 0.04);
    SimpleCurve pureSpread = fitSpreadCurve(md.spreadPillarTimes, md.spreadInstruments, pureBase, pureRates, 0.001);

    double portfolioNPV = 0.0;
    std::cout << "\nTrade NPVs (AADC kernel vs pure C++):\n";
    for (size_t ti = 0; ti < nTrades; ++ti) {
        double pureNPV = AAD_PASSIVE(priceSwap(trades[ti], pureBase, pureSpread));
        double diff = std::fabs(tradeNPVs[ti] - pureNPV);
        std::cout << "  Trade " << std::setw(2) << trades[ti].tradeId
                  << ": AADC=" << std::setw(14) << tradeNPVs[ti]
                  << "  C++=" << std::setw(14) << pureNPV
                  << "  diff=" << diff << "\n";
        portfolioNPV += tradeNPVs[ti];
    }
    std::cout << "  Portfolio NPV = " << portfolioNPV << "\n";

    // =====================================================================
    // Finite difference validation — pure C++, no AADC kernels
    //
    // For each market rate: bump, fit curves from scratch, price all
    // trades, compute central difference. Completely independent of AADC.
    // =====================================================================
    std::cout << "\n--- Finite difference validation (pure C++) ---\n";

    double h = 1e-5;

    // Pure C++ reprice: build rates vector, fit curves, price all trades
    auto pureReprice = [&](const std::vector<double>& rates)
        -> std::vector<double>
    {
        // Build idouble rates (not recording — just passive values)
        std::vector<idouble> r(rates.begin(), rates.end());

        // Rebuild instruments pointing at these rates
        auto baseInst = md.baseInstruments;  // copy — rateIndex stays valid
        auto spreadInst = md.spreadInstruments;

        SimpleCurve base = fitBaseCurve(md.basePillarTimes, baseInst, r, 0.04);
        SimpleCurve spread = fitSpreadCurve(md.spreadPillarTimes, spreadInst, base, r, 0.001);

        std::vector<double> npvs(nTrades);
        for (size_t ti = 0; ti < nTrades; ++ti)
            npvs[ti] = AAD_PASSIVE(priceSwap(trades[ti], base, spread));
        return npvs;
    };

    std::vector<std::vector<double>> fdTradeSens(nTrades, std::vector<double>(nRates, 0.0));
    std::vector<double> fdPortfolioSens(nRates, 0.0);

    // Suppress cout from fitBaseCurve/fitSpreadCurve during FD
    std::streambuf* origBuf = std::cout.rdbuf();

    for (size_t ri = 0; ri < nRates; ++ri) {
        std::vector<double> rUp = baseRates, rDn = baseRates;
        rUp[ri] += h;
        rDn[ri] -= h;

        std::cout.rdbuf(nullptr);
        auto npvUp = pureReprice(rUp);
        auto npvDn = pureReprice(rDn);
        std::cout.rdbuf(origBuf);

        for (size_t ti = 0; ti < nTrades; ++ti) {
            fdTradeSens[ti][ri] = (npvUp[ti] - npvDn[ti]) / (2.0 * h);
            fdPortfolioSens[ri] += fdTradeSens[ti][ri];
        }
    }

    // Validate trade-level
    bool allOk = true;
    std::cout << "\nTrade-level sensitivities (showing non-zero only):\n";
    for (size_t ti = 0; ti < nTrades; ++ti) {
        bool tradeOk = true;
        for (size_t ri = 0; ri < nRates; ++ri) {
            double a = tradeMarketSens[ti][ri];
            double f = fdTradeSens[ti][ri];
            double diff = std::fabs(a - f);
            double rel = (std::fabs(f) > 1e-6) ? diff / std::fabs(f) : diff;
            if (!(rel < 1e-2 || diff < 1.0)) tradeOk = false;
        }
        // Print summary for this trade
        std::cout << "  Trade " << std::setw(2) << ti << ":";
        int shown = 0;
        for (size_t ri = 0; ri < nRates; ++ri) {
            if (std::fabs(fdTradeSens[ti][ri]) > 1.0) {
                if (shown < 3)
                    std::cout << " " << md.rateNames[ri] << "="
                              << std::setw(10) << tradeMarketSens[ti][ri];
                shown++;
            }
        }
        if (shown > 3) std::cout << " ...+" << (shown-3) << " more";
        std::cout << (tradeOk ? "  ok" : "  MISMATCH") << "\n";
        if (!tradeOk) allOk = false;
    }

    // Validate portfolio-level
    std::cout << "\nPortfolio sensitivities:\n";
    std::cout << std::setw(25) << "Market Input"
              << std::setw(16) << "AADC Adjoint"
              << std::setw(16) << "Finite Diff"
              << std::setw(12) << "Diff" << "\n";
    std::cout << std::string(69, '-') << "\n";

    for (size_t i = 0; i < nRates; ++i) {
        double diff = std::fabs(portfolioSens[i] - fdPortfolioSens[i]);
        double rel = (std::fabs(fdPortfolioSens[i]) > 1e-6)
                   ? diff / std::fabs(fdPortfolioSens[i]) : diff;
        bool ok = rel < 1e-2 || diff < 1.0;
        std::cout << std::setw(25) << md.rateNames[i]
                  << std::setw(16) << portfolioSens[i]
                  << std::setw(16) << fdPortfolioSens[i]
                  << std::setw(12) << diff
                  << (ok ? "" : "  MISMATCH") << "\n";
        if (!ok) allOk = false;
    }

    // Also verify sum of trade sens = portfolio sens
    std::cout << "\nSum-of-trades vs portfolio:\n";
    for (size_t ri = 0; ri < nRates; ++ri) {
        double sumTrade = 0.0;
        for (size_t ti = 0; ti < nTrades; ++ti)
            sumTrade += tradeMarketSens[ti][ri];
        double diff = std::fabs(sumTrade - portfolioSens[ri]);
        if (diff > 1.0) {
            std::cout << "  " << md.rateNames[ri] << ": sum=" << sumTrade
                      << " portfolio=" << portfolioSens[ri]
                      << " diff=" << diff << "  MISMATCH\n";
            allOk = false;
        }
    }
    if (allOk) std::cout << "  All match.\n";

    std::cout << "\n" << (allOk ? "All sensitivities match." : "SOME MISMATCHES FOUND.") << "\n";
    return allOk ? 0 : 1;
}
