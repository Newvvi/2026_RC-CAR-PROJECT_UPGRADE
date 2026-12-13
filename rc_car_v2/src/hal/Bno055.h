#pragma once
#include "I2cDevice.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace rc::hal {

// Bosch BNO055 9-axis IMU in NDOF fusion mode.
class Bno055 {
public:
    struct Euler { double headingDeg, rollDeg, pitchDeg; };
    struct Calibration { int sys, gyro, accel, mag; };   // 0..3 each

    // Throws HalError (deviceMissing() when nothing ACKs) or WrongChip.
    Bno055(std::uint8_t address, const std::string& busPath);

    Euler readEuler() const;
    Calibration readCalibration() const;

    // V3: gyro (deg/s, chip axes) and Euler in one 12-byte burst (0x14..0x1F), and linear acceleration
    // (gravity removed, m/s^2, chip axes) from 0x28..0x2D. Units follow UNIT_SEL = 0 (set in the constructor).
    struct Vec3 { double x, y, z; };
    struct GyroEuler { Vec3 gyroDps; Euler euler; };
    GyroEuler readGyroEuler() const;
    Vec3 readLinearAccel() const;
    std::string endpoint() const { return i2c_.endpoint(); }

    struct WrongChip : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

private:
    I2cDevice i2c_;
};

}  // namespace rc::hal
