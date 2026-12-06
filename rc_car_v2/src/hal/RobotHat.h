#pragma once
// SunFounder Robot HAT (MCU at I2C 0x14): PWM timers + steering servo + two DC motors with GPIO direction pins.
// Merges the old PwmController / ServoController / MotorController. Throws HalError on any bus error.
#include "GpioLine.h"
#include "I2cDevice.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace rc::hal {

struct RobotHatConfig {
    std::string i2cBus = "/dev/i2c-1";
    std::uint8_t address = 0x14;
    std::string gpioChip = "/dev/gpiochip0";
    unsigned dirLineMotor1 = 23;   // BCM offsets on Pi 4
    unsigned dirLineMotor2 = 24;
    int motorLeftChannel = 13;
    int motorRightChannel = 12;
    int steerChannel = 2;
    // Steering servo calibration (angle space used by the UI/config)
    double steerLimitMin = -100.0, steerLimitMax = -50.0;
    double servoCenterOffset = 0.0;
    double servoMinPulseUs = 500.0, servoMaxPulseUs = 2500.0;
    bool servoReversed = false;
};

class RobotHat {
public:
    // Opens the bus, programs both timers (= probe: throws if the MCU does not ACK),
    // claims the direction pins and leaves motors stopped.
    explicit RobotHat(const RobotHatConfig& config);
    ~RobotHat();   // best-effort stop
    RobotHat(const RobotHat&) = delete;
    RobotHat& operator=(const RobotHat&) = delete;

    void setSpeed(double percent);   // -100..100
    void setSteering(double angle);  // clamped to steerLimitMin..Max
    std::string endpoint() const { return i2c_.endpoint(); }

private:
    void setTimer(int timer, std::uint16_t prescaler, std::uint16_t period);
    void setChannelValue(int channel, std::uint16_t value);
    void setDutyPercent(int channel, double percent);

    RobotHatConfig cfg_;
    I2cDevice i2c_;
    std::array<std::uint16_t, 4> periods_{};
    std::unique_ptr<GpioLine> dir1_, dir2_;
    int lastDirection_ = 0;
};

}  // namespace rc::hal
