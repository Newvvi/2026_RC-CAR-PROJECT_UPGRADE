#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace rc::hal {

// One slave address on a Linux i2c-dev bus. Opening never probes the chip:
// the first read/write is what tells whether the device answers.
class I2cDevice {
public:
    I2cDevice(std::uint8_t address, const std::string& busPath);
    ~I2cDevice();
    I2cDevice(const I2cDevice&) = delete;
    I2cDevice& operator=(const I2cDevice&) = delete;

    void writeRegister16(std::uint8_t reg, std::uint16_t value) const;   // big-endian (Robot HAT)
    void writeRegister8(std::uint8_t reg, std::uint8_t value) const;
    std::uint8_t readRegister8(std::uint8_t reg) const;
    void readRegisters(std::uint8_t startReg, std::uint8_t* buffer, std::size_t length) const;

    std::string endpoint() const;

private:
    int fd_ = -1;
    std::uint8_t address_;
    std::string busPath_;
};

}  // namespace rc::hal
