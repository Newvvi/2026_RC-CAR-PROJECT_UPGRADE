// Robot HAT(I2C 0x14)로 실제 모터/서보를 구동한다. 생성 순서는 원본과 같다(PWM -> 서보 타이머 -> 모터 타이머).
#include "I2CDevice.h"
#include "MotorController.h"
#include "PwmController.h"
#include "ServoController.h"
#include "Vehicle.h"

namespace {

class HardwareDrive : public DriveOutput {
public:
    HardwareDrive() : i2c_(0x14), pwm_(i2c_), servos_(pwm_), motors_(pwm_) {
        servos_.setCalibration(2, {-100.0, -50.0});   // 원본 P2_MIN/P2_MAX 그대로
    }
    ~HardwareDrive() override {
        try { motors_.stop(); } catch (...) {}
    }
    void setSpeed(double percent) override { motors_.drive(percent); }
    void setSteering(double angle) override { servos_.setAngle(2, angle); }
    std::string describe() const override { return "Robot HAT (I2C 0x14)"; }

private:
    I2cDevice i2c_;
    PwmController pwm_;
    ServoController servos_;
    MotorController motors_;
};

}  // namespace

std::unique_ptr<DriveOutput> makeHardwareDrive() { return std::make_unique<HardwareDrive>(); }
