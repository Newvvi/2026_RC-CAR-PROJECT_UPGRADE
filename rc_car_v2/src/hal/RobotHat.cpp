#include "RobotHat.h"

#include "HalError.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

namespace rc::hal {

RobotHat::RobotHat(const RobotHatConfig& config) : cfg_(config), i2c_(config.address, config.i2cBus) {
    setTimer(0, 351, 4095);   // servo timer (channels 0-3), 50 Hz
    setTimer(3, 847, 849);    // motor timer (channels 12-15)
    // Zero the motors before anything else can fail (a previous crashed run may have left them on).
    setDutyPercent(cfg_.motorLeftChannel, 0.0);
    setDutyPercent(cfg_.motorRightChannel, 0.0);
    dir1_ = std::make_unique<GpioLine>(cfg_.gpioChip, cfg_.dirLineMotor1, false);
    dir2_ = std::make_unique<GpioLine>(cfg_.gpioChip, cfg_.dirLineMotor2, false);
    setSpeed(0.0);
}

RobotHat::~RobotHat() {
    try {
        setDutyPercent(cfg_.motorLeftChannel, 0.0);
        setDutyPercent(cfg_.motorRightChannel, 0.0);
    } catch (...) {
    }
}

void RobotHat::setTimer(int timer, std::uint16_t prescaler, std::uint16_t period) {
    i2c_.writeRegister16(static_cast<std::uint8_t>(0x44 + timer), period);
    i2c_.writeRegister16(static_cast<std::uint8_t>(0x40 + timer), prescaler);
    periods_.at(static_cast<std::size_t>(timer)) = period;
}

void RobotHat::setChannelValue(int channel, std::uint16_t value) {
    if (channel < 0 || channel > 15) throw HalError("PWM channel out of range", EINVAL);
    const std::uint16_t period = periods_.at(static_cast<std::size_t>(channel / 4));
    if (period == 0) throw HalError("PWM timer not configured", EINVAL);
    i2c_.writeRegister16(static_cast<std::uint8_t>(0x20 + channel), std::min(value, period));
}

void RobotHat::setDutyPercent(int channel, double percent) {
    if (channel < 0 || channel > 15) throw HalError("PWM channel out of range", EINVAL);
    const std::uint16_t period = periods_.at(static_cast<std::size_t>(channel / 4));
    percent = std::clamp(percent, 0.0, 100.0);
    setChannelValue(channel, static_cast<std::uint16_t>(std::lround(period * percent / 100.0)));
}

void RobotHat::setSpeed(double percent) {
    if (!std::isfinite(percent)) percent = 0.0;
    percent = std::clamp(percent, -100.0, 100.0);
    if (std::abs(percent) < 0.001) {
        setDutyPercent(cfg_.motorLeftChannel, 0.0);
        setDutyPercent(cfg_.motorRightChannel, 0.0);
        return;
    }
    const bool forward = percent > 0.0;
    const int direction = forward ? 1 : -1;
    if (direction != lastDirection_) {   // cut power briefly before flipping direction pins
        setDutyPercent(cfg_.motorLeftChannel, 0.0);
        setDutyPercent(cfg_.motorRightChannel, 0.0);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        dir2_->set(forward);
        dir1_->set(!forward);
        lastDirection_ = direction;
    }
    setDutyPercent(cfg_.motorLeftChannel, std::abs(percent));
    setDutyPercent(cfg_.motorRightChannel, std::abs(percent));
}

void RobotHat::writeServo(int channel, double angle, bool reversed, double offset) {
    double physical = (reversed ? -angle : angle) + offset;
    physical = std::clamp(physical, -90.0, 90.0);
    const double pulseUs = cfg_.servoMinPulseUs + (physical + 90.0) * (cfg_.servoMaxPulseUs - cfg_.servoMinPulseUs) / 180.0;
    setChannelValue(channel, static_cast<std::uint16_t>(std::lround(pulseUs * 4095.0 / 20000.0)));
}

void RobotHat::setSteering(double angle) {
    if (!std::isfinite(angle)) return;
    angle = std::clamp(angle, cfg_.steerLimitMin, cfg_.steerLimitMax);
    writeServo(cfg_.steerChannel, angle, cfg_.servoReversed, cfg_.servoCenterOffset);
}

void RobotHat::setPan(double angle) {
    if (!std::isfinite(angle)) return;
    writeServo(cfg_.panChannel, std::clamp(angle, cfg_.panMin, cfg_.panMax), cfg_.panReversed, 0.0);
}

void RobotHat::setTilt(double angle) {
    if (!std::isfinite(angle)) return;
    writeServo(cfg_.tiltChannel, std::clamp(angle, cfg_.tiltMin, cfg_.tiltMax), cfg_.tiltReversed, 0.0);
}

}  // namespace rc::hal
