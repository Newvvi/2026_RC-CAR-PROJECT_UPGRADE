// Ego speed filter (ARCHITECTURE_V3 §10), 50 Hz steps with a simulated BNO055 (LIA + gyro, 50 Hz):
//  - command model (deadband, sign, uncalibrated, NaN) and the step response of a calibrated car
//  - ZUPT: after the command goes to 0 the estimate is below 0.05 m/s within 0.3 s of the car stopping
//  - GPS speed bounds the drift of a biased IMU (and is used once per fix, only above 0.5 m/s)
//  - IMU missing or stale: command model only, sigma_v larger; every sensor missing: sigma_v grows, v stays finite
//  - accelerometer bias is learned while standing (ZUPT)
#include "TestUtil.h"
#include "fusion/EgoEstimator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace {

using rc::fusion::EgoConfig;
using rc::fusion::EgoEstimator;
using rc::fusion::EgoInputs;
using rc::fusion::EgoState;

constexpr std::int64_t kStep = 20'000'000;   // 50 Hz

struct Car {
    rc::fusion::ImuHistory imu;
    std::int64_t t = 1'000'000'000;
    double v = 0.0, bias = 0.0;
    std::mt19937 rng{1};
    std::normal_distribution<double> accNoise{0.0, 0.05}, gyroNoise{0.0, 0.002};
    bool imuOn = true;
    // 20 ms with commanded acceleration a (m/s^2); the car stops at 0 and the IMU sees the real change + bias + noise
    void advance(double a) {
        const double next = std::max(0.0, v + a * 0.02);
        const double aTrue = (next - v) / 0.02;
        v = next;
        t += kStep;
        if (!imuOn) return;
        rc::fusion::ImuMotionSample s;
        s.tNs = t;
        s.accelFwd = static_cast<float>(aTrue + bias + accNoise(rng));
        s.yawRateCw = static_cast<float>(gyroNoise(rng));
        imu.push(s);
    }
    EgoInputs inputs(double duty) const {
        EgoInputs in;
        in.tNs = t;
        in.dutyPct = duty;
        in.imuOk = imuOn;
        in.imu = &imu;
        return in;
    }
};

EgoConfig calibrated() {
    EgoConfig c;
    c.mpsPerPct = 0.05;   // 30 % -> (30 - 10) * 0.05 = 1.0 m/s
    c.deadbandPct = 10.0;
    return c;
}

}  // namespace

int main() {
    // command model
    {
        EgoEstimator e(calibrated());
        CHECK_NEAR(e.commandSpeed(30.0), 1.0, 1e-12);
        CHECK_NEAR(e.commandSpeed(-30.0), -1.0, 1e-12);
        CHECK_NEAR(e.commandSpeed(5.0), 0.0, 1e-12);   // inside the deadband
        CHECK_NEAR(e.commandSpeed(std::numeric_limits<double>::quiet_NaN()), 0.0, 1e-12);
        EgoEstimator u;                                   // uncalibrated: no command model
        CHECK_NEAR(u.commandSpeed(80.0), 0.0, 1e-12);
    }

    // step response (30 % -> 1 m/s, car lag 0.3 s), then ZUPT after the stop
    {
        Car car;
        EgoEstimator e(calibrated());
        EgoState s;
        double worst = 0.0;
        for (int k = 0; k < 150; ++k) {   // 3 s driving
            car.advance((1.0 - car.v) / 0.3);
            s = e.step(car.inputs(30.0));
            if (k * 0.02 >= 1.0) worst = std::max(worst, std::abs(s.v - car.v));
        }
        std::printf("  step response: worst |v - true| after 1 s %.3f m/s (sigma %.3f)\n", worst, s.sigmaV);
        CHECK(worst <= 0.10);
        CHECK(s.imuOk && (s.sources & rc::fusion::kEgoCmd) && (s.sources & rc::fusion::kEgoImu));
        CHECK(!s.stationary);
        // command 0: the car brakes to a stop in 0.3 s and stands; check 0.3 s (15 steps) after it stopped
        int kStop = -1;
        double vAtCheck = 1e9;
        bool zupt = false;
        for (int k = 0; k < 100; ++k) {
            car.advance(car.v > 0.0 ? -1.0 / 0.3 : 0.0);
            if (car.v <= 0.0 && kStop < 0) kStop = k;
            s = e.step(car.inputs(0.0));
            if (kStop >= 0 && k == kStop + 15) {
                vAtCheck = std::abs(s.v);
                zupt = s.stationary;
            }
        }
        std::printf("  ZUPT: car stopped %.2f s after the command, |v| %.4f m/s 0.3 s later\n", (kStop + 1) * 0.02, vAtCheck);
        CHECK(kStop > 0);
        CHECK(vAtCheck < 0.05);
        CHECK(zupt);
        CHECK(s.stationary && (s.sources & rc::fusion::kEgoZupt));
        CHECK(std::abs(s.v) < 0.02);
    }

    // GPS bounds the drift of a biased IMU (no command model)
    {
        auto drive = [](bool gps, double& worstLate) {
            Car car;
            car.bias = 0.2;
            EgoEstimator e;   // uncalibrated
            worstLate = 0.0;
            int gpsUsed = 0;
            for (int k = 0; k < 550; ++k) {   // 1 s accelerating to 1.5 m/s, then 10 s cruising
                car.advance(k < 50 ? 1.5 : 0.0);
                EgoInputs in = car.inputs(30.0);
                if (gps) {
                    in.gpsFix = in.gpsHasSpeed = true;
                    in.gpsSpeedMps = car.v;
                    in.gpsStampNs = 1 + k / 50;   // 1 Hz fixes, each seen 50 times
                }
                const EgoState s = e.step(in);
                if (s.sources & rc::fusion::kEgoGps) ++gpsUsed;
                if (k >= 150) worstLate = std::max(worstLate, std::abs(s.v - car.v));
            }
            return gpsUsed;
        };
        double withGps = 0.0, without = 0.0;
        const int used = drive(true, withGps);
        drive(false, without);
        std::printf("  GPS: worst error with %.3f m/s, without %.3f m/s (fixes used %d)\n", withGps, without, used);
        CHECK(withGps <= 0.3);
        CHECK(without > withGps);
        CHECK(used >= 9 && used <= 11);   // once per fix (fixes below 0.5 m/s are skipped)

        EgoEstimator e;
        Car car;
        car.advance(0.0);
        EgoInputs in = car.inputs(20.0);
        in.gpsFix = in.gpsHasSpeed = true;
        in.gpsSpeedMps = 0.3;   // below gpsMinSpeed
        in.gpsStampNs = 7;
        CHECK(!(e.step(in).sources & rc::fusion::kEgoGps));
    }

    // no IMU: command model only, larger sigma; stale IMU is reported as not OK
    {
        Car withImu, noImu;
        noImu.imuOn = false;
        EgoEstimator a(calibrated()), b(calibrated());
        EgoState sa, sb;
        for (int k = 0; k < 150; ++k) {
            withImu.advance((1.0 - withImu.v) / 0.3);
            noImu.advance((1.0 - noImu.v) / 0.3);
            sa = a.step(withImu.inputs(30.0));
            sb = b.step(noImu.inputs(30.0));
        }
        CHECK(!sb.imuOk && sa.imuOk);
        CHECK(std::abs(sb.v - 1.0) < 0.2);
        CHECK(sb.sigmaV > sa.sigmaV);
        withImu.imuOn = false;   // samples stop arriving: stale after 100 ms
        for (int k = 0; k < 8; ++k) {
            withImu.advance(0.0);
            withImu.imuOn = false;
            EgoInputs in = withImu.inputs(30.0);
            in.imuOk = true;   // the device claims OK, but the newest sample is old
            sa = a.step(in);
        }
        CHECK(!sa.imuOk);
    }

    // every sensor missing: sigma_v grows (wider AEB margin), v stays finite; standing still recovers
    {
        Car car;
        car.imuOn = false;
        EgoEstimator e;   // uncalibrated, no IMU, no GPS
        EgoState s;
        float prev = 0.f;
        bool monotonic = true;
        for (int k = 0; k < 250; ++k) {
            car.advance(0.0);
            s = e.step(car.inputs(40.0));
            monotonic = monotonic && s.sigmaV >= prev;
            prev = s.sigmaV;
            CHECK(std::isfinite(s.v) && std::isfinite(s.sigmaV));
        }
        CHECK(monotonic);
        CHECK(s.sigmaV > 1.5f && s.sigmaV <= 5.0f);
        for (int k = 0; k < 20; ++k) {   // 0.4 s without command: ZUPT without IMU
            car.advance(0.0);
            s = e.step(car.inputs(0.0));
        }
        CHECK(s.stationary);
        CHECK(s.sigmaV < 0.15f);
        CHECK(std::abs(s.v) < 0.05f);
    }

    // accelerometer bias is learned while standing; NaN inputs never poison the state
    {
        Car car;
        car.bias = 0.15;
        EgoEstimator e(calibrated());
        EgoState s;
        for (int k = 0; k < 500; ++k) {   // 10 s standing
            car.advance(0.0);
            s = e.step(car.inputs(0.0));
        }
        std::printf("  bias: learned %.3f m/s^2 of 0.150 in 10 s, |v| %.4f\n", s.accelBias, s.v);
        CHECK(s.accelBias >= 0.5 * 0.15 && s.accelBias <= 1.3 * 0.15);
        CHECK(std::abs(s.v) < 0.02);
        rc::fusion::ImuMotionSample bad;
        bad.tNs = car.t + kStep;
        bad.accelFwd = std::numeric_limits<float>::quiet_NaN();
        car.imu.push(bad);
        car.t += kStep;
        s = e.step(car.inputs(std::numeric_limits<double>::quiet_NaN()));
        CHECK(std::isfinite(s.v) && std::isfinite(s.sigmaV) && std::isfinite(s.accelBias));
    }
    return test::finish("test_ego_estimator");
}
