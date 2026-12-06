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
    std::string endpoint() const { return i2c_.endpoint(); }

    struct WrongChip : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

private:
    I2cDevice i2c_;
};

}  // namespace rc::hal
