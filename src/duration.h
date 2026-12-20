#pragma once

#include <algorithm>
#include <cmath>
#include <string>

static bool duration_mode_valid(const std::string & mode, double seconds) {
    if (mode == "auto") {
        return seconds == -1;
    }
    return (mode == "target" || mode == "limit") && std::isfinite(seconds) && seconds >= 0.08 && seconds <= 600;
}

struct DurationPolicy {
    double plan;
    double maximum;
    bool   target;
};

static DurationPolicy duration_policy(const std::string & mode, double seconds, double maximum, bool replay) {
    // A replay keeps the plan the codes were written under, even for a shorter limit.
    if (mode == "auto" || (replay && !mode.empty())) {
        return { 0, maximum, false };
    }
    if (mode == "limit") {
        return { 0, seconds, false };
    }
    return { seconds < 0 ? 0 : std::min(seconds, maximum), maximum, mode == "target" };
}

static double duration_ceiling(double plan, double maximum, bool target) {
    if (target) {
        return std::min(maximum, plan + std::min(20.0, std::max(4.0, plan * 0.1)));
    }
    return plan > 0 ? plan : maximum;
}
