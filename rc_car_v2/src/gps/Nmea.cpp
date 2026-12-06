#include "Nmea.h"
// Ported from legacy_pi_qt_gps/opt_v2_2026-11-09/rc_car_cpp/Nmea.cpp

#include <cmath>
#include <cstdlib>
#include <sstream>

namespace rc::gps::nmea {
namespace {

constexpr double kKnotsToMps = 0.514444;

std::vector<std::string> splitFields(const std::string& body) {
    std::vector<std::string> fields;
    std::string cur;
    for (char c : body) {
        if (c == ',') { fields.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    fields.push_back(cur);
    return fields;
}

bool toDouble(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool toInt(const std::string& s, int& out) {
    double d;
    if (!toDouble(s, d)) return false;
    out = static_cast<int>(d);
    return true;
}

// "$GNRMC,...*HH" -> 체크섬을 뗀 본문("GNRMC,...")
bool bodyOf(const std::string& line, std::string& body) {
    if (line.size() < 7 || line[0] != '$') return false;
    const auto star = line.find('*');
    body = line.substr(1, star == std::string::npos ? std::string::npos : star - 1);
    return true;
}

}  // namespace

bool checksumOk(const std::string& s, bool strict) {
    if (s.size() < 4 || s[0] != '$') return false;
    const auto star = s.find('*');
    if (star == std::string::npos) return !strict;
    if (star + 3 > s.size()) return false;
    unsigned char sum = 0;
    for (std::size_t i = 1; i < star; ++i) sum ^= static_cast<unsigned char>(s[i]);
    char* end = nullptr;
    const std::string hex = s.substr(star + 1, 2);
    const long expect = std::strtol(hex.c_str(), &end, 16);
    if (end == hex.c_str() || *end != '\0') return false;
    return sum == static_cast<unsigned char>(expect);
}

bool parseCoordinate(const std::string& value, const std::string& hemisphere, double& out) {
    double raw;
    if (!toDouble(value, raw) || raw < 0.0 || hemisphere.size() != 1) return false;
    const double degrees = std::floor(raw / 100.0);
    const double minutes = raw - degrees * 100.0;
    if (minutes >= 60.0) return false;
    double dec = degrees + minutes / 60.0;
    const char h = hemisphere[0];
    if (h == 'S' || h == 'W') dec = -dec;
    else if (h != 'N' && h != 'E') return false;
    out = dec;
    return true;
}

double haversineM(double lat1, double lon1, double lat2, double lon2) {
    const double rad = M_PI / 180.0;
    const double dLat = (lat2 - lat1) * rad, dLon = (lon2 - lon1) * rad;
    const double a = std::sin(dLat / 2) * std::sin(dLat / 2) +
                     std::cos(lat1 * rad) * std::cos(lat2 * rad) * std::sin(dLon / 2) * std::sin(dLon / 2);
    return 2.0 * 6371000.0 * std::atan2(std::sqrt(a), std::sqrt(1.0 - a));
}

bool Parser::feed(const std::string& line) {
    std::string body;
    if (!bodyOf(line, body)) return false;
    const auto f = splitFields(body);
    if (f[0].size() != 5) return false;
    const std::string talker = f[0].substr(0, 2);
    const std::string type = f[0].substr(2, 3);

    if (type == "RMC") {
        if (f.size() < 10) return false;
        fix_.utc = f[1];
        fix_.date = f[9];
        fix_.stamp = Clock::now();
        const bool active = (f[2] == "A") && !(f.size() > 12 && f[12] == "N");
        double lat, lon;
        if (!active || !parseCoordinate(f[3], f[4], lat) || !parseCoordinate(f[5], f[6], lon)) {
            fix_.valid = false;
            return true;                       // 상태 갱신(위치 없음)
        }
        fix_.valid = true;
        fix_.lat = lat;
        fix_.lon = lon;
        double v;
        fix_.hasSpeed = toDouble(f[7], v);
        if (fix_.hasSpeed) fix_.speedMps = v * kKnotsToMps;
        fix_.hasCourse = toDouble(f[8], v);
        if (fix_.hasCourse) fix_.courseDeg = v;
        return true;
    }

    if (type == "GGA") {
        if (f.size() < 10) return false;
        int q;
        fix_.quality = toInt(f[6], q) ? q : -1;
        int n;
        fix_.satellites = toInt(f[7], n) ? n : -1;
        double h;
        fix_.hdop = toDouble(f[8], h) ? h : -1.0;
        return false;
    }

    if (type == "GSV") {
        // $GPGSV,총문장수,현재번호,보이는위성수,{PRN,고도,방위,SNR}x4[,signalId]
        if (f.size() < 4) return false;
        int msg = 0;
        if (!toInt(f[2], msg)) return false;
        auto& list = gsv_[talker];
        if (msg == 1) list.clear();
        for (std::size_t i = 4; i + 3 < f.size(); i += 4) {
            SatInfo s;
            s.talker = talker;
            if (!toInt(f[i], s.prn)) continue;
            toInt(f[i + 1], s.elevation);
            toInt(f[i + 2], s.azimuth);
            if (!toInt(f[i + 3], s.snr)) s.snr = -1;
            list.push_back(s);
        }
        return false;
    }
    return false;
}

std::vector<SatInfo> Parser::satellites() const {
    std::vector<SatInfo> all;
    for (const auto& kv : gsv_) all.insert(all.end(), kv.second.begin(), kv.second.end());
    return all;
}

}  // namespace rc::gps::nmea
