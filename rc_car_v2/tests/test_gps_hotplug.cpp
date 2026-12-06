// GPS hot-plug without hardware: a pseudo-terminal stands in for a USB GPS. A symlink matching the
// candidate glob is created/removed to simulate plugging/unplugging while the service keeps running.
#include "TestUtil.h"
#include "gps/GpsService.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <pty.h>
#include <termios.h>
#include <thread>
#include <unistd.h>

namespace {

std::string withSum(const std::string& body) {
    unsigned char s = 0;
    for (char c : body) s ^= static_cast<unsigned char>(c);
    char hex[4];
    std::snprintf(hex, sizeof(hex), "%02X", s);
    return "$" + body + "*" + hex + "\r\n";
}

struct FakeGps {
    int master = -1, slave = -1;
    std::string link;
    std::atomic<bool> run{false};
    std::thread writer;

    bool plug(const std::string& linkPath, bool nmea) {
        if (::openpty(&master, &slave, nullptr, nullptr, nullptr) != 0) return false;
        termios t{};
        ::tcgetattr(slave, &t);
        ::cfmakeraw(&t);
        ::tcsetattr(slave, TCSANOW, &t);
        link = linkPath;
        std::filesystem::remove(link);
        if (::symlink(::ttyname(slave), link.c_str()) != 0) return false;
        run = true;
        writer = std::thread([this, nmea] {
            int n = 0;
            while (run.load()) {
                std::string msg;
                if (nmea) {
                    msg = withSum("GPGGA,0631" + std::to_string(10 + n % 50) + ".00,3735.1810,N,12705.8476,E,1,07,1.1,40.0,M,20.0,M,,") +
                          withSum("GNRMC,0631" + std::to_string(10 + n % 50) + ".00,A,3735.1810,N,12705.8476,E,0.0,0.0,061226,,,A");
                } else {
                    msg = "AT+OK random modem chatter\r\n";
                }
                if (::write(master, msg.data(), msg.size()) < 0) break;
                ++n;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
        return true;
    }

    void unplug() {
        run = false;
        if (writer.joinable()) writer.join();
        std::filesystem::remove(link);
        if (master >= 0) ::close(master);   // reader sees EIO/HUP
        if (slave >= 0) ::close(slave);
        master = slave = -1;
    }
    ~FakeGps() { unplug(); }
};

bool waitFor(const std::function<bool()>& cond, int timeoutMs) {
    const auto until = rc::Clock::now() + std::chrono::milliseconds(timeoutMs);
    while (rc::Clock::now() < until) {
        if (cond()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return cond();
}

}  // namespace

int main() {
    char tmpl[] = "/tmp/rc_gps_XXXXXX";
    const std::string dir = ::mkdtemp(tmpl);

    rc::gps::GpsConfig cfg;
    cfg.candidates = {dir + "/ttyGPS*", dir + "/ttyOTHER*"};
    cfg.bauds = {9600, 38400};
    cfg.probeWindowMs = 400;
    cfg.scanIntervalMs = 200;
    cfg.candidateCooldownMs = 600;
    cfg.staleTimeoutMs = 1000;

    rc::gps::GpsService gps(cfg);
    gps.start();

    // 1) nothing plugged
    CHECK(waitFor([&] { return gps.snapshot().label() == "NO_GPS"; }, 1000));
    std::printf("  no device: %s (%s)\n", gps.snapshot().label().c_str(), gps.snapshot().health.detail.c_str());

    // 2) a serial device that is not a GPS stays NO_GPS
    {
        FakeGps modem;
        CHECK(modem.plug(dir + "/ttyOTHER0", false));
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        CHECK_EQ_STR(gps.snapshot().label(), "NO_GPS");
        std::printf("  non-NMEA device: %s (%s)\n", gps.snapshot().label().c_str(), gps.snapshot().health.detail.c_str());
    }

    // 3) plug a GPS -> detected and FIX without restart
    {
        FakeGps dev;
        CHECK(dev.plug(dir + "/ttyGPS0", true));
        CHECK(waitFor([&] { return gps.snapshot().label() == "FIX"; }, 5000));
        const auto s = gps.snapshot();
        std::printf("  plugged: %s %s@%d lat=%.6f sats=%d\n", s.label().c_str(), s.device.c_str(), s.baud, s.fix.lat, s.fix.satellites);
        CHECK_EQ_STR(s.device, dir + "/ttyGPS0");
        CHECK_NEAR(s.fix.lat, 37.0 + 35.1810 / 60.0, 1e-6);
        CHECK(s.fix.satellites == 7);
        CHECK(s.sentences > 0);

        // 4) unplug -> NO_GPS
        dev.unplug();
        CHECK(waitFor([&] { return gps.snapshot().label() == "NO_GPS"; }, 3000));
        std::printf("  unplugged: %s (%s)\n", gps.snapshot().label().c_str(), gps.snapshot().health.detail.c_str());
    }

    // 5) replug -> detected again
    {
        FakeGps dev;
        CHECK(dev.plug(dir + "/ttyGPS1", true));
        CHECK(waitFor([&] { return gps.snapshot().label() == "FIX"; }, 5000));
        CHECK(gps.snapshot().health.reconnects >= 1);
        std::printf("  replugged: %s reconnects=%u\n", gps.snapshot().label().c_str(), gps.snapshot().health.reconnects);
    }


    // 6) USB is probed before the built-in UART: a silent ttyAMA* listed first must not delay a ttyUSB* GPS,
    //    and stop() must stay prompt while a slow UART probe is in progress.
    {
        rc::gps::GpsConfig c2 = cfg;
        c2.candidates = {dir + "/ttyAMA*", dir + "/ttyUSB*"};
        c2.probeWindowMs = 1000;   // a UART pass would cost >= 2 s
        c2.bauds = {9600, 38400};
        FakeGps uart, usb;
        CHECK(uart.plug(dir + "/ttyAMA0", false));
        CHECK(usb.plug(dir + "/ttyUSB0", true));
        rc::gps::GpsService g2(c2);
        const auto start = rc::Clock::now();
        g2.start();
        CHECK(waitFor([&] { return g2.snapshot().label() == "FIX"; }, 1500));
        CHECK(rc::secondsSince(start) < 1.5);
        CHECK_EQ_STR(g2.snapshot().device, dir + "/ttyUSB0");
        std::printf("  usb-first: %s on %s after %.2f s\n", g2.snapshot().label().c_str(), g2.snapshot().device.c_str(), rc::secondsSince(start));
        usb.unplug();
        CHECK(waitFor([&] { return g2.snapshot().label() == "NO_GPS"; }, 3000));
        std::this_thread::sleep_for(std::chrono::milliseconds(300));   // service is now probing the silent UART
        const auto ts = rc::Clock::now();
        g2.stop();
        CHECK(rc::secondsSince(ts) < 0.4);
    }

    const auto t0 = rc::Clock::now();
    gps.stop();
    CHECK(rc::secondsSince(t0) < 1.5);

    rc::gps::GpsConfig off;
    off.enabled = false;
    rc::gps::GpsService disabled(off);
    disabled.start();
    CHECK_EQ_STR(disabled.snapshot().label(), "DISABLED");

    std::filesystem::remove_all(dir);
    return test::finish("test_gps_hotplug");
}
