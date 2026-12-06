#include "I2cDevice.h"

#include "HalError.h"

#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <linux/i2c-dev.h>
#include <linux/i2c.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace rc::hal {

I2cDevice::I2cDevice(std::uint8_t address, const std::string& busPath) : address_(address), busPath_(busPath) {
    fd_ = ::open(busPath.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0) throwErrno("open " + busPath);
    if (::ioctl(fd_, I2C_SLAVE, address_) < 0) {
        const int err = errno;
        ::close(fd_);
        fd_ = -1;
        throw HalError("I2C_SLAVE " + endpoint(), err);
    }
}

I2cDevice::~I2cDevice() {
    if (fd_ >= 0) ::close(fd_);
}

std::string I2cDevice::endpoint() const {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%s:0x%02X", busPath_.c_str(), address_);
    return buf;
}

void I2cDevice::writeRegister16(std::uint8_t reg, std::uint16_t value) const {
    const std::uint8_t data[3] = {reg, static_cast<std::uint8_t>(value >> 8U), static_cast<std::uint8_t>(value & 0xFFU)};
    if (::write(fd_, data, sizeof(data)) != static_cast<ssize_t>(sizeof(data))) throwErrno("I2C write " + endpoint());
}

void I2cDevice::writeRegister8(std::uint8_t reg, std::uint8_t value) const {
    const std::uint8_t data[2] = {reg, value};
    if (::write(fd_, data, sizeof(data)) != static_cast<ssize_t>(sizeof(data))) throwErrno("I2C write " + endpoint());
}

std::uint8_t I2cDevice::readRegister8(std::uint8_t reg) const {
    std::uint8_t v = 0;
    readRegisters(reg, &v, 1);
    return v;
}

void I2cDevice::readRegisters(std::uint8_t startReg, std::uint8_t* buffer, std::size_t length) const {
    if (buffer == nullptr || length == 0 || length > std::numeric_limits<__u16>::max())
        throw HalError("invalid I2C read buffer", EINVAL);
    i2c_msg msgs[2]{};
    msgs[0].addr = address_;
    msgs[0].len = 1;
    msgs[0].buf = &startReg;
    msgs[1].addr = address_;
    msgs[1].flags = I2C_M_RD;
    msgs[1].len = static_cast<__u16>(length);
    msgs[1].buf = buffer;
    i2c_rdwr_ioctl_data xfer{};
    xfer.msgs = msgs;
    xfer.nmsgs = 2;
    if (::ioctl(fd_, I2C_RDWR, &xfer) < 0) throwErrno("I2C read " + endpoint());
}

}  // namespace rc::hal
