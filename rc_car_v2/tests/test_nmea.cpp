#include "TestUtil.h"
#include "gps/Nmea.h"

namespace nmea = rc::gps::nmea;

int main() {
    // Checksums
    const std::string rmc = "$GNRMC,063105.00,A,3735.1810,N,12705.8476,E,0.5,90.0,180826,,,A*7C";
    // recompute: build a valid sentence programmatically to avoid hand-typed checksum mistakes
    auto withSum = [](const std::string& body) {
        unsigned char s = 0;
        for (char c : body) s ^= static_cast<unsigned char>(c);
        char hex[4];
        std::snprintf(hex, sizeof(hex), "%02X", s);
        return "$" + body + "*" + hex;
    };
    const std::string good = withSum("GNRMC,063105.00,A,3735.1810,N,12705.8476,E,0.5,90.0,180826,,,A");
    CHECK(nmea::checksumOk(good, true));
    std::string bad = good;
    bad[bad.size() - 1] = bad.back() == '0' ? '1' : '0';
    CHECK(!nmea::checksumOk(bad, true));
    CHECK(!nmea::checksumOk("$GNRMC,1,2,3", true));
    CHECK(nmea::checksumOk("$GNRMC,1,2,3", false));
    CHECK(!nmea::checksumOk("garbage", false));
    (void)rmc;

    double v;
    CHECK(nmea::parseCoordinate("3735.1810", "N", v));
    CHECK_NEAR(v, 37.0 + 35.1810 / 60.0, 1e-9);
    CHECK(nmea::parseCoordinate("12705.8476", "W", v));
    CHECK(v < 0);
    CHECK(!nmea::parseCoordinate("3799.0", "N", v));   // minutes >= 60
    CHECK(!nmea::parseCoordinate("", "N", v));

    nmea::Parser p;
    CHECK(p.feed(good));
    CHECK(p.fix().valid);
    CHECK_NEAR(p.fix().lat, 37.0 + 35.1810 / 60.0, 1e-9);
    CHECK(p.fix().hasSpeed);
    CHECK_NEAR(p.fix().speedMps, 0.5 * 0.514444, 1e-6);

    CHECK(!p.feed(withSum("GPGGA,063105.00,3735.1810,N,12705.8476,E,1,08,0.9,40.0,M,20.0,M,,")));
    CHECK(p.fix().satellites == 8);
    CHECK_NEAR(p.fix().hdop, 0.9, 1e-9);

    CHECK(p.feed(withSum("GNRMC,063106.00,V,,,,,,,180826,,,N")));
    CHECK(!p.fix().valid);

    p.feed(withSum("GPGSV,1,1,02,01,40,083,46,02,17,308,"));
    CHECK(p.satellites().size() == 2);
    CHECK(p.satellites()[1].snr == -1);

    CHECK_NEAR(nmea::haversineM(37.0, 127.0, 37.0, 127.0), 0.0, 1e-9);
    CHECK_NEAR(nmea::haversineM(37.0, 127.0, 37.001, 127.0), 111.19, 0.5);
    return test::finish("test_nmea");
}
