#include "DeviceHealth.h"

#include "Log.h"

namespace rc {

const char* toString(DeviceStatus s) {
    switch (s) {
        case DeviceStatus::Disabled: return "DISABLED";
        case DeviceStatus::Absent: return "ABSENT";
        case DeviceStatus::Ok: return "OK";
        case DeviceStatus::Fault: return "FAULT";
    }
    return "?";
}

HealthCell::HealthCell(std::string name, DeviceStatus initial) : name_(std::move(name)) {
    health_.status = initial;
    health_.since = Clock::now();
}

void HealthCell::set(DeviceStatus status, const std::string& detail, const std::string& endpoint) {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        changed = status != health_.status || detail != health_.detail;
        if (status != health_.status) {
            health_.since = Clock::now();
            if (status == DeviceStatus::Ok) {
                if (everOk_) ++health_.reconnects;
                everOk_ = true;
            }
        }
        health_.status = status;
        health_.detail = detail;
        if (!endpoint.empty() || status != DeviceStatus::Ok) health_.endpoint = endpoint;
    }
    if (changed) {
        const LogLevel level = status == DeviceStatus::Fault ? LogLevel::Warn : LogLevel::Info;
        logf(level, name_, std::string(toString(status)) + (detail.empty() ? "" : " - " + detail) +
                               (endpoint.empty() ? "" : " [" + endpoint + "]"));
    }
}

DeviceHealth HealthCell::get() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return health_;
}

}  // namespace rc
