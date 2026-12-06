#pragma once
// Low-level drivers throw HalError. Device services catch it and turn it into a DeviceStatus;
// nothing above the services ever sees an exception from hardware.
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

namespace rc::hal {

class HalError : public std::runtime_error {
public:
    HalError(const std::string& what, int err) : std::runtime_error(what + (err ? std::string(": ") + std::strerror(err) : "")), errno_(err) {}
    int code() const noexcept { return errno_; }

    // "Nothing is there" (unplugged / not wired) as opposed to "something is there but misbehaves".
    bool deviceMissing() const noexcept {
        return errno_ == ENOENT || errno_ == ENODEV || errno_ == ENXIO || errno_ == EREMOTEIO || errno_ == EIO;
    }

private:
    int errno_;
};

[[noreturn]] inline void throwErrno(const std::string& what) { throw HalError(what, errno); }

}  // namespace rc::hal
