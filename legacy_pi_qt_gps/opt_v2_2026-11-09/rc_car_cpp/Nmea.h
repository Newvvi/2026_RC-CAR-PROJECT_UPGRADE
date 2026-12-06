#pragma once
// NMEA 0183 문장 파서 (RMC / GGA / GSV). 하드웨어 GPS와 휴대폰 GPS가 같이 쓴다.
#include "Common.h"

#include <map>
#include <string>
#include <vector>

struct GpsFix {
    bool valid = false;                 // RMC 상태가 A(유효)인가
    double lat = 0.0, lon = 0.0;        // 십진 도
    bool hasSpeed = false;  double speedMps = 0.0;    // RMC 대지속도
    bool hasCourse = false; double courseDeg = 0.0;   // RMC 진행방향(진북 기준)
    int satellites = -1;                // GGA 사용 위성 수 (모르면 -1)
    double hdop = -1.0;                 // GGA (모르면 -1)
    int quality = -1;                   // GGA: 0 없음, 1 GPS, 2 DGPS, 4 RTK fixed, 5 RTK float
    bool hasDerivedSpeed = false; double derivedSpeedMps = 0.0;  // 위치 차분 속도(서비스가 채움)
    std::string utc, date;
    Clock::time_point stamp{};          // 마지막 RMC를 받은 시각
};

struct SatInfo {
    std::string talker;                 // GP, GL, GA, GB ...
    int prn = 0, elevation = -1, azimuth = -1, snr = -1;   // snr: dB-Hz (-1이면 추적 안 함)
};

namespace nmea {

// "$....*HH" 체크섬 검사. '*'가 없으면 strict=false일 때 통과시킨다.
bool checksumOk(const std::string& sentence, bool strict = false);

// ddmm.mmmm + N/S/E/W -> 십진 도. 형식이 이상하면 false.
bool parseCoordinate(const std::string& value, const std::string& hemisphere, double& out);

// 두 지점 사이 거리(m)
double haversineM(double lat1, double lon1, double lat2, double lon2);

class Parser {
public:
    // 문장 하나를 넣는다. 위치 문장(RMC)이 처리되면 true를 돌려준다.
    bool feed(const std::string& line);
    const GpsFix& fix() const { return fix_; }
    std::vector<SatInfo> satellites() const;     // 가장 최근 GSV 전체

private:
    GpsFix fix_;
    std::map<std::string, std::vector<SatInfo>> gsv_;
};

}  // namespace nmea
