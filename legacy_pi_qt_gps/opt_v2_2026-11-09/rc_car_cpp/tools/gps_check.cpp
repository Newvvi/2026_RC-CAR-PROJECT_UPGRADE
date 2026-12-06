// gps_check — GPS 모듈이 제대로 동작하는지, 얼마나 정확하고 안정적인지 확인하는 도구 (메인 프로그램과 별개)
// 사용: ./gps_check serial:/dev/ttyACM0:38400 [측정초=60] [--csv 파일.csv] [--raw N]
//       ./gps_check phone:10.40.202.172:5000 120
// 측정 중 장치를 '가만히 둔 채' 재면, 위치가 흔들리는 정도(CEP50/R95)가 곧 실제 정확도다.
#include "GpsSource.h"
#include "Nmea.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct Sample { double t, lat, lon, speed; int sats; double hdop; int quality; };

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<std::size_t>(p * (v.size() - 1))];
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " SPEC [seconds=60] [--csv file] [--raw N]\n"
                  << "  SPEC: serial[:DEV[:BAUD]] | phone[:IP[:PORT]]\n";
        return 2;
    }
    GpsSpec spec;
    std::string err;
    if (!GpsSpec::parse(argv[1], spec, err) || spec.kind == GpsSpec::Kind::None) {
        std::cerr << "SPEC 오류: " << (err.empty() ? "none은 쓸 수 없음" : err) << "\n";
        return 2;
    }
    double seconds = 60.0;
    std::string csvPath;
    int rawLines = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--csv" && i + 1 < argc) csvPath = argv[++i];
        else if (a == "--raw" && i + 1 < argc) rawLines = std::atoi(argv[++i]);
        else seconds = std::atof(argv[i]);
    }

    auto source = makeGpsSource(spec);
    std::cout << "GPS 확인: " << source->describe() << " / " << seconds << "초 측정 (장치를 움직이지 말고 하늘이 트인 곳에 두세요)\n";

    nmea::Parser parser;
    std::vector<Sample> samples;
    std::vector<double> snrMeans;
    std::uint64_t ok = 0, bad = 0;
    double firstFixAt = -1.0;
    int printedRaw = 0;
    const auto t0 = Clock::now();
    auto lastPrint = t0;
    std::uint64_t lastOk = 0;

    while (secondsSince(t0) < seconds) {
        std::string line;
        if (!source->readLine(line, 200)) continue;
        if (printedRaw < rawLines) { std::cout << "RAW " << line << "\n"; ++printedRaw; }
        if (!nmea::checksumOk(line)) { ++bad; continue; }
        ++ok;
        const bool updated = parser.feed(line);
        if (line.compare(3, 3, "GSV") == 0) {
            double sum = 0; int n = 0;
            for (const auto& s : parser.satellites()) if (s.snr > 0) { sum += s.snr; ++n; }
            if (n > 0) snrMeans.push_back(sum / n);
        }
        if (updated && parser.fix().valid) {
            const GpsFix& f = parser.fix();
            const double t = secondsSince(t0);
            if (firstFixAt < 0) firstFixAt = t;
            samples.push_back({t, f.lat, f.lon, f.hasSpeed ? f.speedMps : -1.0, f.satellites, f.hdop, f.quality});
        }
        if (secondsSince(lastPrint) >= 1.0) {
            const GpsFix& f = parser.fix();
            std::printf("t=%3.0fs  %s  sats=%d hdop=%.1f q=%d  lat=%.7f lon=%.7f  rx=%llu/s bad=%llu\n", secondsSince(t0),
                        f.valid ? "FIX   " : "NO-FIX", f.satellites, f.hdop, f.quality, f.lat, f.lon,
                        static_cast<unsigned long long>(ok - lastOk), static_cast<unsigned long long>(bad));
            lastOk = ok;
            lastPrint = Clock::now();
        }
    }

    std::cout << "\n===== 요약 =====\n";
    std::printf("문장: 정상 %llu / 체크섬 오류 %llu", static_cast<unsigned long long>(ok), static_cast<unsigned long long>(bad));
    if (ok + bad > 0) std::printf("  (오류율 %.1f%%)", 100.0 * bad / static_cast<double>(ok + bad));
    std::printf("\n");
    if (ok == 0) {
        std::cout << "데이터가 전혀 들어오지 않았습니다. 포트 이름, 연결, 속도(baud)를 확인하세요. 처음 몇 줄은 --raw 20 으로 볼 수 있습니다.\n";
        return 1;
    }
    if (samples.empty()) {
        std::cout << "위치(FIX)를 한 번도 잡지 못했습니다. 안테나가 하늘을 보는지(실외/창가), 케이블이 안테나 단자에 꽂혀 있는지 확인하세요.\n";
        return 1;
    }
    std::printf("첫 FIX까지: %.1f초   위치 갱신: %zu회 (%.2f Hz)\n", firstFixAt, samples.size(), samples.size() / seconds);

    double meanLat = 0, meanLon = 0, sats = 0, hdop = 0;
    int satN = 0, hdopN = 0;
    std::vector<int> qcount(9, 0);
    for (const auto& s : samples) {
        meanLat += s.lat; meanLon += s.lon;
        if (s.sats >= 0) { sats += s.sats; ++satN; }
        if (s.hdop >= 0) { hdop += s.hdop; ++hdopN; }
        if (s.quality >= 0 && s.quality < 9) ++qcount[s.quality];
    }
    meanLat /= samples.size();
    meanLon /= samples.size();
    std::vector<double> dist;
    for (const auto& s : samples) dist.push_back(nmea::haversineM(meanLat, meanLon, s.lat, s.lon));
    std::printf("위치 흔들림(평균 위치 기준, 정지 상태일 때만 의미 있음): CEP50 %.2f m | R95 %.2f m | 최대 %.2f m\n",
                percentile(dist, 0.50), percentile(dist, 0.95), *std::max_element(dist.begin(), dist.end()));
    if (satN) std::printf("평균 사용 위성: %.1f개\n", sats / satN);
    if (hdopN) std::printf("평균 HDOP: %.2f\n", hdop / hdopN);
    if (!snrMeans.empty()) {
        double m = 0;
        for (double v : snrMeans) m += v;
        std::printf("평균 신호세기(C/N0): %.1f dB-Hz  (GSV %zu회) <- 안테나/설치 위치 비교에 쓰세요\n", m / snrMeans.size(), snrMeans.size());
    }
    const char* names[] = {"없음", "GPS", "DGPS", "PPS", "RTK fixed", "RTK float", "추정", "수동", "시뮬"};
    for (int q = 0; q < 9; ++q) if (qcount[q]) std::printf("  품질 %d (%s): %d회\n", q, names[q], qcount[q]);

    if (!csvPath.empty()) {
        std::ofstream f(csvPath);
        f << "t_s,lat,lon,speed_mps,sats,hdop,quality\n" << std::fixed;
        for (const auto& s : samples) f << std::setprecision(3) << s.t << "," << std::setprecision(8) << s.lat << "," << s.lon << "," << std::setprecision(3) << s.speed << "," << s.sats << "," << s.hdop << "," << s.quality << "\n";
        std::cout << "CSV 저장: " << csvPath << "\n";
    }
    return 0;
}
