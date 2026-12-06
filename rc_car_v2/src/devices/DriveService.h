#pragma once
// Motor board (Robot HAT) supervision + VehicleController.
//  mode "hardware":  probe/reconnect the HAT in the background; driving is inhibited while it is not OK.
//  mode "simulated": no hardware touched, status OK (UI / logic development).
//  mode "off":       status DISABLED, driving inhibited.
#include "Vehicle.h"
#include "core/DeviceHealth.h"
#include "hal/RobotHat.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace rc {

struct DriveConfig {
    std::string mode = "hardware";   // hardware | simulated | off
    hal::RobotHatConfig hat;
    VehicleConfig vehicle;
    int keepAliveMs = 1000;          // periodic write to detect an unplugged board while idle
};

struct DriveSnapshot {
    DeviceHealth health;
    VehicleController::State vehicle;
    std::string mode;
};

class DriveService {
public:
    explicit DriveService(DriveConfig config);
    ~DriveService();
    DriveService(const DriveService&) = delete;
    DriveService& operator=(const DriveService&) = delete;

    void start();
    void stop();   // motors off, steering centred, threads joined
    VehicleController& vehicle() { return *vehicle_; }
    DriveSnapshot snapshot() const;

private:
    class ManagedOutput;
    void run();
    void runLoop();
    bool sleepInterruptible(int ms);

    DriveConfig cfg_;
    HealthCell health_{"MOTOR"};
    std::unique_ptr<ManagedOutput> output_;
    std::unique_ptr<VehicleController> vehicle_;
    std::thread thread_;
    std::atomic<bool> stop_{false};
    std::mutex wakeMutex_;
    std::condition_variable wake_;
};

}  // namespace rc
