#include "Bno055.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>

namespace rc::hal {
namespace {
constexpr std::uint8_t REG_CHIP_ID = 0x00, REG_PAGE_ID = 0x07, REG_EULER = 0x1A, REG_CALIB_STAT = 0x35;
constexpr std::uint8_t REG_UNIT_SEL = 0x3B, REG_OPR_MODE = 0x3D, REG_PWR_MODE = 0x3E;
constexpr std::uint8_t CHIP_ID = 0xA0, MODE_CONFIG = 0x00, MODE_NDOF = 0x0C;
constexpr std::uint8_t REG_GYR_DATA = 0x14, REG_LIA_DATA = 0x28;

void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

std::int16_t le16(const std::uint8_t* d) {
    return static_cast<std::int16_t>(static_cast<std::uint16_t>(d[0]) | (static_cast<std::uint16_t>(d[1]) << 8U));
}
}  // namespace

Bno055::Bno055(std::uint8_t address, const std::string& busPath) : i2c_(address, busPath) {
    // Probe first (fast fail when nothing is wired), then allow the boot delay if the chip is still starting.
    std::uint8_t id = i2c_.readRegister8(REG_CHIP_ID);
    if (id != CHIP_ID) {
        sleepMs(700);   // power-on boot time
        id = i2c_.readRegister8(REG_CHIP_ID);
    }
    if (id != CHIP_ID) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "unexpected CHIP_ID 0x%02X (want 0xA0)", id);
        throw WrongChip(buf);
    }
    i2c_.writeRegister8(REG_PAGE_ID, 0x00);
    i2c_.writeRegister8(REG_OPR_MODE, MODE_CONFIG);
    sleepMs(25);
    i2c_.writeRegister8(REG_PWR_MODE, 0x00);
    i2c_.writeRegister8(REG_UNIT_SEL, 0x00);
    sleepMs(10);
    i2c_.writeRegister8(REG_OPR_MODE, MODE_NDOF);
    sleepMs(20);
}

Bno055::Euler Bno055::readEuler() const {
    std::array<std::uint8_t, 6> d{};
    i2c_.readRegisters(REG_EULER, d.data(), d.size());
    return {le16(&d[0]) / 16.0, le16(&d[2]) / 16.0, le16(&d[4]) / 16.0};
}

Bno055::GyroEuler Bno055::readGyroEuler() const {
    std::array<std::uint8_t, 12> d{};
    i2c_.readRegisters(REG_GYR_DATA, d.data(), d.size());   // 0x14..0x19 gyro, 0x1A..0x1F Euler
    GyroEuler g{};
    g.gyroDps = {le16(&d[0]) / 16.0, le16(&d[2]) / 16.0, le16(&d[4]) / 16.0};
    g.euler = {le16(&d[6]) / 16.0, le16(&d[8]) / 16.0, le16(&d[10]) / 16.0};
    return g;
}

Bno055::Vec3 Bno055::readLinearAccel() const {
    std::array<std::uint8_t, 6> d{};
    i2c_.readRegisters(REG_LIA_DATA, d.data(), d.size());
    return {le16(&d[0]) / 100.0, le16(&d[2]) / 100.0, le16(&d[4]) / 100.0};
}

Bno055::Calibration Bno055::readCalibration() const {
    const std::uint8_t v = i2c_.readRegister8(REG_CALIB_STAT);
    return {(v >> 6) & 3, (v >> 4) & 3, (v >> 2) & 3, v & 3};
}

}  // namespace rc::hal
