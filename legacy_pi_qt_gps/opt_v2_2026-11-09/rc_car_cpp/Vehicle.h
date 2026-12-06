#pragma once
// 차량 구동을 안전하게 감싸는 계층.
//  - 리스(lease): W/S를 누를 때마다 주행 허가가 leaseMs 만큼 연장된다. 키를 떼면(반복 입력이 끊기면) 자동 정지.
//    leaseMs=0 이면 원래 코드처럼 한 번 누르면 계속 달리는 토글 방식.
//  - 하트비트: 메인 루프가 멈추면(카메라 블로킹, 예외 등) 워치독 스레드가 모터를 끈다.
//  - 하드웨어 오류(I2C 등)가 나도 프로그램이 죽지 않고, 정지를 계속 시도한다.
#include "Common.h"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

class DriveOutput {
public:
    virtual ~DriveOutput() = default;
    virtual void setSpeed(double percent) = 0;      // -100..100 (음수=후진)
    virtual void setSteering(double angle) = 0;     // 서보 보정 좌표계 각도
    virtual std::string describe() const = 0;
};

std::unique_ptr<DriveOutput> makeHardwareDrive();   // HardwareDrive.cpp (Robot HAT: I2C 0x14)
std::unique_ptr<DriveOutput> makeNullDrive();       // 모터를 건드리지 않는 연습/테스트용

struct VehicleConfig {
    int leaseMs = 600;
    double accelPctPerSec = 0.0;       // 0이면 즉시 반영(원래 동작). >0이면 가속을 이 속도로 제한(정지는 항상 즉시)
    int heartbeatTimeoutMs = 700;
    double steerCenter = -75.0;        // 원본 P2_CENTER
    double steerMin = -90.0;           // 원본 P2_MIN은 -100이지만 서보 물리각이 -90에서 잘려 실효 하한은 -90
    double steerMax = -50.0;
    double steerStep = 1.0;
    double speedSetting = 30.0, speedMin = 10.0, speedMax = 100.0, speedStep = 5.0;
};

class VehicleController {
public:
    struct State {
        double speedSetting = 0, driveCommand = 0, target = 0, steering = 0;
        int leaseRemainingMs = -1;      // 주행 중이고 리스 방식일 때만 >= 0
        bool fault = false;
        bool blocked = false;
        std::string blockReason, lastEvent, output;
        double lastEventAgeS = -1.0;
    };

    VehicleController(std::unique_ptr<DriveOutput> output, VehicleConfig config = {});
    ~VehicleController();
    VehicleController(const VehicleController&) = delete;
    VehicleController& operator=(const VehicleController&) = delete;

    void start();                       // 워치독 스레드 시작
    void heartbeat();                   // 메인 루프가 살아 있음을 알림 (첫 호출 이후부터 감시)

    bool drive(int direction);          // +1 전진, -1 후진 (리스 갱신). 차단 상태면 false
    void stop();                        // 즉시 정지
    void emergencyStop(const std::string& reason);
    void setBlocked(bool blocked, const std::string& reason);   // 차단 중에는 주행 명령을 무시하고 정지

    void steerBy(double delta);
    void steerCenter();
    void changeSpeedSetting(double delta);

    State state() const;

private:
    void watchdog();
    void tickLocked(Clock::time_point now);
    void applyLocked(double dtSec);
    void recordEventLocked(const std::string& text);
    void setSteeringLocked(double angle);

    std::unique_ptr<DriveOutput> out_;
    VehicleConfig cfg_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;
    bool quit_ = false;

    double speedSetting_;
    double target_ = 0.0;
    double current_ = 0.0;
    double steering_;
    Clock::time_point leaseUntil_{};
    Clock::time_point lastTick_{};
    bool fault_ = false;
    bool blocked_ = false;
    std::string blockReason_;
    std::string lastEvent_;
    Clock::time_point lastEventTime_{};
    bool hasEvent_ = false;

    bool beatEnabled_ = false;
    Clock::time_point lastBeat_{};
};
