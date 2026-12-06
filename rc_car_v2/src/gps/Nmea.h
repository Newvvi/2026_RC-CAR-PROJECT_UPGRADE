#pragma once
// NMEA 0183 parser (RMC / GGA / GSV). Ported from opt_v2 (Nmea.h) unchanged in behaviour,
// plus strict checksum mode used for device auto-detection.
#include "core/Clock.h"

#include <map>
#include <string>
#include <vector>

namespace rc::gps {

struct GpsFix {
    bool valid = false;                 // RMC status A
    double lat = 0.0, lon = 0.0;        // decimal degrees
    bool hasSpeed = false;  double speedMps = 0.0;
    bool hasCourse = false; double courseDeg = 0.0;
    int satellites = -1;                // GGA satellites in use (-1 unknown)
    double hdop = -1.0;
    int quality = -1;                   // GGA: 0 none, 1 GPS, 2 DGPS, 4 RTK fixed, 5 RTK float
    bool hasDerivedSpeed = false; double derivedSpeedMps = 0.0;
    std::string utc, date;
    Clock::time_point stamp{};          // when the last RMC arrived
};

struct SatInfo {
    std::string talker;
    int prn = 0, elevation = -1, azimuth = -1, snr = -1;
};

namespace nmea {

// "$....*HH". Without '*': passes only when strict == false.
bool checksumOk(const std::string& sentence, bool strict);
bool parseCoordinate(const std::string& value, const std::string& hemisphere, double& out);
double haversineM(double lat1, double lon1, double lat2, double lon2);

class Parser {
public:
    // Returns true when a position sentence (RMC) was processed.
    bool feed(const std::string& line);
    const GpsFix& fix() const { return fix_; }
    std::vector<SatInfo> satellites() const;
    void reset() { fix_ = GpsFix{}; gsv_.clear(); }

private:
    GpsFix fix_;
    std::map<std::string, std::vector<SatInfo>> gsv_;
};

}  // namespace nmea
}  // namespace rc::gps
