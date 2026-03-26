#pragma once

#include <map>
#include <string>
#include <vector>

#include "aadc/idouble.h"
#include "aadc/aadc.h"

struct DFRegistry {

    std::map<std::pair<std::string, double>, size_t> index;
    std::vector<idouble>              idoubles;
    std::vector<std::string>          curveIds;
    std::vector<double>               times;
    std::vector<double>               values;
    std::vector<aadc::AADCArgument>   arguments;
    std::vector<aadc::AADCResult>     results;

    DFRegistry() { idoubles.reserve(512); }

    // Called from SimpleCurve::discount(). Creates entry + markAsInput on first hit.
    idouble& getOrCreate(const std::string& curveId, double t) {
        auto key = std::make_pair(curveId, t);
        auto it = index.find(key);
        if (it != index.end())
            return idoubles[it->second];

        size_t idx = idoubles.size();
        idoubles.push_back(idouble(1.0));
        arguments.push_back(idoubles.back().markAsInput());
        index[key] = idx;
        curveIds.push_back(curveId);
        times.push_back(t);
        values.push_back(1.0);
        return idoubles.back();
    }

    void clear() {
        index.clear();
        idoubles.clear();
        curveIds.clear();
        times.clear();
        values.clear();
        arguments.clear();
        results.clear();
        idoubles.reserve(512);
    }

    size_t size() const { return idoubles.size(); }
};
