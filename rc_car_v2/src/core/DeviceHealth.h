#pragma once
// Common status model for every hardware/runtime module.
#include "Clock.h"

#include <cstdint>
#include <mutex>
#include <string>

namespace rc {

enum class DeviceStatus { Disabled, Absent, Ok, Fault };

const char* toString(DeviceStatus s);

struct DeviceHealth {
    DeviceStatus status = DeviceStatus::Absent;
    std::string detail;           // human readable reason ("no NMEA on /dev/serial0", ...)
    std::string endpoint;         // "/dev/ttyACM0@9600", "i2c-1:0x28", ...
    Clock::time_point since{};    // when status last changed
    std::uint32_t reconnects = 0; // Absent/Fault -> Ok transitions after the first
    bool ok() const { return status == DeviceStatus::Ok; }
};

// Thread-safe holder. set() logs status changes once.
class HealthCell {
public:
    explicit HealthCell(std::string name, DeviceStatus initial = DeviceStatus::Absent);

    void set(DeviceStatus status, const std::string& detail, const std::string& endpoint = {});
    DeviceHealth get() const;
    const std::string& name() const { return name_; }

private:
    std::string name_;
    mutable std::mutex mutex_;
    DeviceHealth health_;
    bool everOk_ = false;
};

}  // namespace rc
