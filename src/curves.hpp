#pragma once
// SimpleCurve — piecewise-linear zero rate curve with DF registration.
//
// Used in the curve kernel: discount(t) computes exp(-zr*t) and
// optionally registers the DF into a DFRegistry for collection.

#include <vector>
#include <string>
#include <iostream>
#include <cmath>
#include "aadc/idouble.h"
#include "aadc/aadc.h"
#include "aadc/aadc_std_type_traits.h"
#include "aadc/computeblocks/LevenbergMarquardtBlock.hpp"

#include "df_registry.hpp"

class SimpleCurve {
public:
    SimpleCurve() = default;

    SimpleCurve(const std::vector<double>& pillarTimes,
                const std::vector<idouble>& zeroRates)
        : pillarTimes_(pillarTimes), zeroRates_(zeroRates) {}

    // When registry attached: returns the registered idouble for (curveId, t).
    //   Trade kernel recording: creates entry if new, returns input idouble.
    //   Curve kernel recording: caller sets the DF value separately.
    // When no registry: computes from zero rates directly.
    idouble discount(double t) const {
        if (registry_)
            return registry_->getOrCreate(curveId_, t);
        idouble zr = interpZeroRate(t);
        return exp(-zr * t);
    }

    void setRegistry(DFRegistry* reg, const std::string& curveId) {
        registry_ = reg;
        curveId_  = curveId;
    }
    void detachRegistry() { registry_ = nullptr; }

    idouble zeroRateAt(double t) const { return interpZeroRate(t); }

private:
    idouble interpZeroRate(double t) const {
        if (pillarTimes_.empty()) return idouble(0.0);
        if (t <= pillarTimes_.front()) return zeroRates_.front();
        if (t >= pillarTimes_.back())  return zeroRates_.back();
        for (size_t i = 1; i < pillarTimes_.size(); ++i) {
            if (t <= pillarTimes_[i]) {
                double w = (t - pillarTimes_[i-1]) /
                           (pillarTimes_[i] - pillarTimes_[i-1]);
                return zeroRates_[i-1] * (1.0 - w) + zeroRates_[i] * w;
            }
        }
        return zeroRates_.back();
    }

    std::vector<double>  pillarTimes_;
    std::vector<idouble> zeroRates_;
    DFRegistry*          registry_ = nullptr;
    std::string          curveId_;
};

// ---------------------------------------------------------------------------
// Instrument helpers
// ---------------------------------------------------------------------------

inline idouble depositRate(const SimpleCurve& curve, double T) {
    idouble df = curve.discount(T);
    return (1.0 / df - 1.0) / T;
}

inline idouble swapRate(const SimpleCurve& curve, double T) {
    idouble annuity = 0.0;
    int years = static_cast<int>(T + 0.5);
    for (int y = 1; y <= years; ++y)
        annuity = annuity + curve.discount(static_cast<double>(y));
    return (1.0 - curve.discount(T)) / annuity;
}

// ---------------------------------------------------------------------------
// Base curve fitting via LM
// ---------------------------------------------------------------------------

struct CurveFittingFunctor {
    typedef idouble Scalar;
    typedef Eigen::Matrix<idouble, Eigen::Dynamic, 1> iVec;
    typedef Eigen::Matrix<idouble, Eigen::Dynamic, Eigen::Dynamic> iMat;

    struct Instrument {
        double maturity;
        size_t rateIndex;
        bool isSwap;
    };

    std::vector<Instrument> instruments;
    std::vector<double> pillarTimes;
    const std::vector<idouble>& marketRates;

    CurveFittingFunctor(const std::vector<Instrument>& insts,
                        const std::vector<double>& pillars,
                        const std::vector<idouble>& rates)
        : instruments(insts), pillarTimes(pillars), marketRates(rates) {}

    int operator()(const iVec& x, iVec& fvec) const {
        std::vector<idouble> zr(x.size());
        for (int i = 0; i < x.size(); ++i) zr[i] = x[i];
        SimpleCurve curve(pillarTimes, zr);

        fvec.resize(values());
        for (size_t i = 0; i < instruments.size(); ++i) {
            idouble modelRate = instruments[i].isSwap
                ? swapRate(curve, instruments[i].maturity)
                : depositRate(curve, instruments[i].maturity);
            fvec[i] = modelRate - marketRates[instruments[i].rateIndex];
        }
        return 0;
    }

    int df(const iVec& x, iMat& fjac) const {
        iVec fBase(values());
        (*this)(x, fBase);
        idouble h = 1e-6;
        fjac.resize(values(), inputs());
        for (int i = 0; i < inputs(); ++i) {
            iVec xUp = x; xUp[i] = xUp[i] + h;
            iVec xDn = x; xDn[i] = xDn[i] - h;
            iVec fUp(values()), fDn(values());
            (*this)(xUp, fUp);
            (*this)(xDn, fDn);
            for (int j = 0; j < values(); ++j)
                fjac(j, i) = (fUp[j] - fDn[j]) / (2.0 * h);
        }
        return 0;
    }

    int inputs() const { return static_cast<int>(pillarTimes.size()); }
    int values() const { return static_cast<int>(instruments.size()); }
};

inline SimpleCurve fitBaseCurve(
    const std::vector<double>& pillarTimes,
    const std::vector<CurveFittingFunctor::Instrument>& instruments,
    const std::vector<idouble>& marketRates,
    double initialGuess = 0.04)
{
    CurveFittingFunctor functor(instruments, pillarTimes, marketRates);
    aadc::AADCEigen::LevenbergMarquardt<CurveFittingFunctor> lm(functor);

    Eigen::Matrix<idouble, Eigen::Dynamic, 1> x(pillarTimes.size());
    for (int i = 0; i < x.size(); ++i) x[i] = initialGuess;
    lm.minimize(x);

    std::vector<idouble> zeroRates(x.size());
    for (int i = 0; i < x.size(); ++i) zeroRates[i] = x[i];

    std::cout << "  Fitted base curve (" << pillarTimes.size() << " pillars):";
    for (int i = 0; i < x.size(); ++i)
        std::cout << " " << AAD_PASSIVE(zeroRates[i]) * 100.0 << "%";
    std::cout << "\n";

    return SimpleCurve(pillarTimes, zeroRates);
}

// ---------------------------------------------------------------------------
// Spread curve fitting
// ---------------------------------------------------------------------------

struct SpreadFittingFunctor {
    typedef idouble Scalar;
    typedef Eigen::Matrix<idouble, Eigen::Dynamic, 1> iVec;
    typedef Eigen::Matrix<idouble, Eigen::Dynamic, Eigen::Dynamic> iMat;

    struct SpreadInstrument {
        double maturity;
        size_t rateIndex;
    };

    std::vector<SpreadInstrument> instruments;
    std::vector<double> pillarTimes;
    const SimpleCurve& baseCurve;
    const std::vector<idouble>& marketRates;

    SpreadFittingFunctor(const std::vector<SpreadInstrument>& insts,
                         const std::vector<double>& pillars,
                         const SimpleCurve& base,
                         const std::vector<idouble>& rates)
        : instruments(insts), pillarTimes(pillars), baseCurve(base), marketRates(rates) {}

    int operator()(const iVec& x, iVec& fvec) const {
        std::vector<idouble> totalZR(x.size());
        for (int i = 0; i < x.size(); ++i)
            totalZR[i] = baseCurve.zeroRateAt(pillarTimes[i]) + x[i];
        SimpleCurve spreadCurve(pillarTimes, totalZR);

        fvec.resize(values());
        for (size_t i = 0; i < instruments.size(); ++i) {
            idouble sr = swapRate(spreadCurve, instruments[i].maturity)
                       - swapRate(baseCurve, instruments[i].maturity);
            fvec[i] = sr - marketRates[instruments[i].rateIndex];
        }
        return 0;
    }

    int df(const iVec& x, iMat& fjac) const {
        iVec fBase(values());
        (*this)(x, fBase);
        idouble h = 1e-6;
        fjac.resize(values(), inputs());
        for (int i = 0; i < inputs(); ++i) {
            iVec xUp = x; xUp[i] = xUp[i] + h;
            iVec xDn = x; xDn[i] = xDn[i] - h;
            iVec fUp(values()), fDn(values());
            (*this)(xUp, fUp);
            (*this)(xDn, fDn);
            for (int j = 0; j < values(); ++j)
                fjac(j, i) = (fUp[j] - fDn[j]) / (2.0 * h);
        }
        return 0;
    }

    int inputs() const { return static_cast<int>(pillarTimes.size()); }
    int values() const { return static_cast<int>(instruments.size()); }
};

inline SimpleCurve fitSpreadCurve(
    const std::vector<double>& pillarTimes,
    const std::vector<SpreadFittingFunctor::SpreadInstrument>& instruments,
    const SimpleCurve& baseCurve,
    const std::vector<idouble>& marketRates,
    double initialGuess = 0.001)
{
    SpreadFittingFunctor functor(instruments, pillarTimes, baseCurve, marketRates);
    aadc::AADCEigen::LevenbergMarquardt<SpreadFittingFunctor> lm(functor);

    Eigen::Matrix<idouble, Eigen::Dynamic, 1> x(pillarTimes.size());
    for (int i = 0; i < x.size(); ++i) x[i] = initialGuess;
    lm.minimize(x);

    std::vector<idouble> totalZR(x.size());
    for (int i = 0; i < x.size(); ++i)
        totalZR[i] = baseCurve.zeroRateAt(pillarTimes[i]) + x[i];

    std::cout << "  Fitted spread curve (" << pillarTimes.size() << " pillars):";
    for (int i = 0; i < x.size(); ++i)
        std::cout << " +" << AAD_PASSIVE(x[i]) * 10000.0 << "bp";
    std::cout << "\n";

    return SimpleCurve(pillarTimes, totalZR);
}
