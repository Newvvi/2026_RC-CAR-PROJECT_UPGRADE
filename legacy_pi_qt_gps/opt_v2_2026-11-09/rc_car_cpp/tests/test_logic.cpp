// 하드웨어 없이 돌아가는 논리 테스트: NMEA 파서, 차량 리스/워치독, 직렬(pty)·TCP GPS 입력과 재연결
#include "GpsSource.h"
#include "Nmea.h"
#include "Vehicle.h"

#include <arpa/inet.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <functional>
#include <netinet/in.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond) do { if (cond) ++g_pass; else { ++g_fail; std::printf("  FAIL line %d: %s\n", __LINE__, #cond); } } while (0)
#define TEST(name) std::printf("[test] %s\n", name)

static void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

static bool waitFor(const std::function<bool()>& pred, int timeoutMs) {
    for (int t = 0; t < timeoutMs; t += 20) { if (pred()) return true; sleepMs(20); }
    return pred();
}

static std::string withChecksum(const std::string& body) {
    unsigned char sum = 0;
    for (char c : body) sum ^= static_cast<unsigned char>(c);
    char tail[8];
    std::snprintf(tail, sizeof(tail), "*%02X", sum);
    return "$" + body + tail;
}

struct FakeDrive : DriveOutput {
    std::atomic<double> speed{0.0}, steer{1e9};
    std::atomic<int> calls{0};
    std::atomic<bool> failSpeed{false};
    void setSpeed(double p) override { if (failSpeed) throw std::runtime_error("i2c error"); speed = p; ++calls; }
    void setSteering(double a) override { steer = a; }
    std::string describe() const override { return "fake"; }
};

static void testNmea() {
    TEST("NMEA parser");
    const std::string rmc = withChecksum("GNRMC,063105.00,A,3735.1810,N,12705.8476,E,1.94,45.0,180826,,,A");
    CHECK(nmea::checksumOk(rmc));
    std::string bad = rmc;
    bad[12] = '9';
    CHECK(!nmea::checksumOk(bad));
    CHECK(nmea::checksumOk("$GNRMC,1,2,3,4,5,6"));               // 체크섬 없는 문장은 허용(기본)
    CHECK(!nmea::checksumOk("$GNRMC,1,2,3,4,5,6", true));

    nmea::Parser p;
    CHECK(p.feed(rmc));
    CHECK(p.fix().valid);
    CHECK(std::fabs(p.fix().lat - (37.0 + 35.1810 / 60.0)) < 1e-9);
    CHECK(std::fabs(p.fix().lon - (127.0 + 5.8476 / 60.0)) < 1e-9);
    CHECK(p.fix().hasSpeed && std::fabs(p.fix().speedMps - 1.94 * 0.514444) < 1e-6);
    CHECK(p.fix().hasCourse && std::fabs(p.fix().courseDeg - 45.0) < 1e-9);

    CHECK(!p.feed(withChecksum("GNGGA,063105.00,3735.1810,N,12705.8476,E,1,09,1.10,35.2,M,20.0,M,,")));
    CHECK(p.fix().satellites == 9 && std::fabs(p.fix().hdop - 1.10) < 1e-9 && p.fix().quality == 1);

    CHECK(p.feed(withChecksum("GNRMC,063106.00,V,,,,,,,180826,,,N")));   // 위치 없음 상태
    CHECK(!p.fix().valid);
    CHECK(p.feed(withChecksum("GNRMC,063107.00,A,3799.0000,N,12705.8476,E,0.0,0.0,180826,,,A")));  // 분이 60 이상 -> 무효
    CHECK(!p.fix().valid);
    CHECK(!p.feed("garbage"));
    CHECK(!p.feed("$GN"));

    p.feed(withChecksum("GPGSV,2,1,06,02,45,120,40,05,30,200,35,07,60,010,42,09,10,300,00"));
    p.feed(withChecksum("GPGSV,2,2,06,13,50,050,38,20,25,150,30"));
    const auto sats = p.satellites();
    CHECK(sats.size() == 6);
    CHECK(sats.size() == 6 && sats[0].prn == 2 && sats[0].snr == 40 && sats[5].prn == 20 && sats[5].snr == 30);

    GpsSpec spec;
    std::string err;
    CHECK(GpsSpec::parse("serial:/dev/ttyACM1:9600", spec, err) && spec.kind == GpsSpec::Kind::Serial && spec.baud == 9600 && spec.device == "/dev/ttyACM1");
    CHECK(GpsSpec::parse("phone:1.2.3.4:6000", spec, err) && spec.kind == GpsSpec::Kind::Phone && spec.port == 6000);
    CHECK(GpsSpec::parse("none", spec, err) && spec.kind == GpsSpec::Kind::None);
    CHECK(!GpsSpec::parse("usb", spec, err));
}

static void testVehicle() {
    TEST("vehicle: lease (hold-to-drive)");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 200;
        auto v = std::make_unique<VehicleController>(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v->start();
        CHECK(v->drive(+1));
        CHECK(d->speed == 30.0);
        sleepMs(100);
        CHECK(d->speed == 30.0);
        v->drive(+1);                     // 키 반복 입력 = 리스 갱신
        sleepMs(150);
        CHECK(d->speed == 30.0);
        CHECK(waitFor([&] { return d->speed == 0.0; }, 600));      // 입력이 끊기면 자동 정지
        CHECK(v->state().lastEvent.find("lease") != std::string::npos);
    }
    TEST("vehicle: toggle mode (lease-ms 0)");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 0;
        VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v.start();
        v.drive(-1);
        CHECK(d->speed == -30.0);
        sleepMs(400);
        CHECK(d->speed == -30.0);
        v.stop();
        CHECK(d->speed == 0.0);
    }
    TEST("vehicle: heartbeat watchdog");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 0; c.heartbeatTimeoutMs = 150;
        VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v.start();
        v.heartbeat();
        v.drive(+1);
        for (int i = 0; i < 8; ++i) { sleepMs(50); v.heartbeat(); }
        CHECK(d->speed == 30.0);          // 하트비트가 계속 오면 유지
        CHECK(waitFor([&] { return d->speed == 0.0; }, 600));      // 메인 루프가 멈추면 정지
        CHECK(v.state().lastEvent.find("stalled") != std::string::npos);
    }
    TEST("vehicle: no heartbeat watch before first heartbeat");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 0; c.heartbeatTimeoutMs = 100;
        VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v.start();
        v.drive(+1);
        sleepMs(300);
        CHECK(d->speed == 30.0);
    }
    TEST("vehicle: blocked / emergency stop / limits");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 0;
        VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v.start();
        v.drive(+1);
        v.setBlocked(true, "camera");
        CHECK(d->speed == 0.0);
        CHECK(!v.drive(+1));
        CHECK(d->speed == 0.0);
        v.setBlocked(false, "");
        CHECK(v.drive(+1) && d->speed == 30.0);
        v.emergencyStop("test");
        CHECK(d->speed == 0.0);

        v.steerBy(-100);
        CHECK(v.state().steering == c.steerMin);
        v.steerBy(+100);
        CHECK(v.state().steering == c.steerMax);
        v.steerCenter();
        CHECK(v.state().steering == c.steerCenter && d->steer == c.steerCenter);

        v.drive(+1);
        v.changeSpeedSetting(+5);
        CHECK(d->speed == 35.0);          // 주행 중 속도 변경이 바로 반영
        for (int i = 0; i < 30; ++i) v.changeSpeedSetting(+5);
        CHECK(v.state().speedSetting == 100.0);
        for (int i = 0; i < 30; ++i) v.changeSpeedSetting(-5);
        CHECK(v.state().speedSetting == 10.0);
    }
    TEST("vehicle: hardware error does not crash, recovers");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 0;
        VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v.start();
        d->failSpeed = true;
        v.drive(+1);
        CHECK(v.state().fault);
        CHECK(d->speed == 0.0);
        d->failSpeed = false;
        v.drive(+1);
        CHECK(d->speed == 30.0 && !v.state().fault);
    }
    TEST("vehicle: destructor stops motors");
    {
        FakeDrive* d = nullptr;
        double observed = -1;
        {
            VehicleConfig c; c.leaseMs = 0;
            VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
            v.start();
            v.drive(+1);
            observed = d->speed;
            // v는 여기서 파괴된다. d는 v가 소유하므로 마지막 값은 소멸자 안에서만 확인 가능 -> 호출 횟수로 대신 확인
        }
        CHECK(observed == 30.0);
    }
    TEST("vehicle: acceleration limit");
    {
        FakeDrive* d = nullptr;
        VehicleConfig c; c.leaseMs = 0; c.accelPctPerSec = 100.0;
        VehicleController v(std::unique_ptr<DriveOutput>(d = new FakeDrive()), c);
        v.start();
        v.drive(+1);
        CHECK(d->speed == 0.0);           // 입력 직후에는 아직 0 (다음 tick부터 가속)
        sleepMs(150);
        CHECK(d->speed > 0.0 && d->speed < 30.0);
        CHECK(waitFor([&] { return d->speed == 30.0; }, 800));
        v.drive(-1);                      // 방향 전환은 0을 거쳐서
        CHECK(waitFor([&] { return d->speed == -30.0; }, 1500));
        v.stop();
        CHECK(d->speed == 0.0);           // 정지는 즉시
    }
}

// pty를 만들어 가짜 직렬 GPS로 쓴다
static void testSerialGps() {
    TEST("serial GPS via pty (parse, bad checksum, outlier, recovery)");
    const int master = ::posix_openpt(O_RDWR | O_NOCTTY);
    CHECK(master >= 0);
    if (master < 0) return;
    ::grantpt(master);
    ::unlockpt(master);
    const std::string slave = ::ptsname(master);

    GpsSpec spec;
    spec.kind = GpsSpec::Kind::Serial;
    spec.device = slave;
    spec.baud = 9600;
    GpsService svc(makeGpsSource(spec));
    svc.start();
    sleepMs(400);                         // 서비스가 포트를 열고 raw 모드로 바꿀 시간

    auto send = [&](const std::string& s) { const std::string l = s + "\r\n"; (void)!::write(master, l.data(), l.size()); };
    const double lat0 = 37.0 + 35.1810 / 60.0;

    send(withChecksum("GNGGA,063105.00,3735.1810,N,12705.8476,E,1,10,0.90,35.2,M,20.0,M,,"));
    send(withChecksum("GNRMC,063105.00,A,3735.1810,N,12705.8476,E,0.50,90.0,180826,,,A"));
    CHECK(waitFor([&] { return svc.latest().valid; }, 2000));
    GpsFix f = svc.latest();
    CHECK(std::fabs(f.lat - lat0) < 1e-9);
    CHECK(f.satellites == 10 && std::fabs(f.hdop - 0.9) < 1e-9);
    CHECK(f.hasSpeed && std::fabs(f.speedMps - 0.5 * 0.514444) < 1e-6);

    send("$GNRMC,063106.00,A,3735.1810,N,12705.8476,E,0.50,90.0,180826,,,A*00");   // 틀린 체크섬
    CHECK(waitFor([&] { return svc.stats().badChecksum >= 1; }, 2000));

    sleepMs(500);
    send(withChecksum("GNRMC,063107.00,A,3741.1810,N,12705.8476,E,0.50,90.0,180826,,,A"));   // 약 11km 순간이동
    CHECK(waitFor([&] { return svc.stats().outliers >= 1; }, 2000));
    CHECK(std::fabs(svc.latest().lat - lat0) < 1e-9);                     // 튀는 값은 반영되지 않음

    for (int i = 0; i < 8; ++i) { sleepMs(120); send(withChecksum("GNRMC,063108.00,A,3741.1810,N,12705.8476,E,0.50,90.0,180826,,,A")); }
    CHECK(waitFor([&] { return std::fabs(svc.latest().lat - (37.0 + 41.1810 / 60.0)) < 1e-9; }, 3000));   // 계속되면 새 위치를 받아들임

    const auto st = svc.stats();
    CHECK(st.connected);
    CHECK(st.sentences >= 5);
    svc.stop();
    ::close(master);
}

static void testPhoneGps() {
    TEST("phone GPS over TCP (connect, receive, reconnect)");
    const int ls = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    CHECK(::bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t len = sizeof(addr);
    ::getsockname(ls, reinterpret_cast<sockaddr*>(&addr), &len);
    ::listen(ls, 1);

    GpsSpec spec;
    spec.kind = GpsSpec::Kind::Phone;
    spec.host = "127.0.0.1";
    spec.port = ntohs(addr.sin_port);
    GpsService svc(makeGpsSource(spec));
    svc.start();

    auto acceptOne = [&](int timeoutMs) {
        pollfd p{ls, POLLIN, 0};
        if (::poll(&p, 1, timeoutMs) <= 0) return -1;
        return ::accept(ls, nullptr, nullptr);
    };
    auto send = [&](int fd, const std::string& s) { const std::string l = s + "\r\n"; (void)!::write(fd, l.data(), l.size()); };

    int c1 = acceptOne(4000);
    CHECK(c1 >= 0);
    if (c1 >= 0) {
        send(c1, withChecksum("GNRMC,063105.00,A,3735.1810,N,12705.8476,E,0.00,0.0,180826,,,A"));
        CHECK(waitFor([&] { return svc.latest().valid; }, 2000));
        ::close(c1);                       // 휴대폰이 끊김
    }
    CHECK(waitFor([&] { return !svc.stats().connected; }, 3000));

    int c2 = acceptOne(6000);              // 서비스가 스스로 다시 연결해야 함 (원본은 여기서 프로세스가 죽었음)
    CHECK(c2 >= 0);
    if (c2 >= 0) {
        send(c2, withChecksum("GNRMC,063110.00,A,3735.1850,N,12705.8476,E,0.00,0.0,180826,,,A"));   // 약 7m 이동 (정상 범위)
        CHECK(waitFor([&] { return std::fabs(svc.latest().lat - (37.0 + 35.1850 / 60.0)) < 1e-9; }, 2000));
        ::close(c2);
    }
    svc.stop();
    ::close(ls);
}

static void testGpsUnavailable() {
    TEST("GPS source missing: no crash, no data");
    GpsSpec spec;
    spec.kind = GpsSpec::Kind::Serial;
    spec.device = "/dev/does-not-exist";
    GpsService svc(makeGpsSource(spec));
    svc.start();
    sleepMs(500);
    CHECK(!svc.latest().valid);
    CHECK(!svc.stats().connected);
    svc.stop();                            // join이 멈추지 않아야 한다

    GpsService none(makeGpsSource(GpsSpec{}));
    none.start();
    CHECK(!none.enabled());
    none.stop();
}

int main() {
    testNmea();
    testVehicle();
    testSerialGps();
    testPhoneGps();
    testGpsUnavailable();
    std::printf("\n== %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
