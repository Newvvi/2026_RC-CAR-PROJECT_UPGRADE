#include "Ui.h"

#include <cmath>
#include <cstdio>
#include <sstream>

namespace {

const cv::Scalar kWhite(235, 235, 235), kGray(160, 160, 160), kGreen(80, 220, 80),
    kYellow(60, 220, 230), kRed(70, 70, 255), kPanel(34, 34, 34);

void putLine(cv::Mat& img, int row, const std::string& text, const cv::Scalar& color) {
    cv::putText(img, text, cv::Point(8, 16 + row * 20), cv::FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv::LINE_AA);
}

std::string fmt(const char* f, double a) { char b[96]; std::snprintf(b, sizeof(b), f, a); return b; }
std::string fmt2(const char* f, double a, double b2) { char b[128]; std::snprintf(b, sizeof(b), f, a, b2); return b; }

std::string vehicleState(const HudData& h, cv::Scalar& color) {
    const auto& v = h.vehicle;
    std::ostringstream s;
    if (v.blocked) { color = kRed; s << "BLOCKED: " << v.blockReason; }
    else if (v.target > 0) { color = kGreen; s << "FORWARD " << fmt("%+.0f%%", v.driveCommand); }
    else if (v.target < 0) { color = kYellow; s << "REVERSE " << fmt("%+.0f%%", v.driveCommand); }
    else { color = kWhite; s << "STOP"; }
    if (v.leaseRemainingMs >= 0) s << fmt("  lease %.2fs", v.leaseRemainingMs / 1000.0);
    s << fmt("   steer %.1f", v.steering) << fmt("   set %.0f%%", v.speedSetting);
    return s.str();
}

}  // namespace

cv::Mat composeUi(const cv::Mat& cam, const DetectionResult& det, bool detFresh, const cv::Mat& map, const HudData& hud) {
    const int camW = cam.cols, camH = cam.rows;
    const int totalH = camH + kHudHeight;
    const int mapW = map.empty() ? 0 : map.cols;
    cv::Mat canvas(totalH, camW + mapW, CV_8UC3, kPanel);

    cam.copyTo(canvas(cv::Rect(0, 0, camW, camH)));

    // 검출 박스 (카메라 영역 안에서만 그린다)
    if (detFresh) {
        cv::Mat view = canvas(cv::Rect(0, 0, camW, camH));
        for (std::size_t i = 0; i < det.boxes.size(); ++i) {
            const cv::Rect& b = det.boxes[i];
            cv::rectangle(view, b, kGreen, 2);
            std::string label = "P" + std::to_string(i + 1);
            if (i < det.relMeters.size()) {
                const auto& m = det.relMeters[i];
                label += fmt(" %.1fm", std::hypot(m.x, m.y));
            }
            if (i < det.confidences.size()) label += fmt(" %.0f%%", det.confidences[i] * 100.0);
            cv::putText(view, label, cv::Point(b.x, std::max(b.y - 5, 14)), cv::FONT_HERSHEY_SIMPLEX, 0.45, kGreen, 1, cv::LINE_AA);
        }
    }
    if (hud.camStalled)
        cv::putText(canvas, "NO CAMERA FRAME", cv::Point(12, camH / 2), cv::FONT_HERSHEY_SIMPLEX, 0.9, kRed, 2, cv::LINE_AA);
    if (hud.recording) {
        cv::circle(canvas, cv::Point(camW - 18, 18), 7, kRed, -1);
        cv::putText(canvas, "REC", cv::Point(camW - 62, 23), cv::FONT_HERSHEY_SIMPLEX, 0.5, kRed, 1, cv::LINE_AA);
    }

    // 상태 패널
    cv::Mat hudView = canvas(cv::Rect(0, camH, camW, kHudHeight));
    int row = 0;
    cv::Scalar color = kWhite;
    const std::string st = vehicleState(hud, color);
    putLine(hudView, row++, st, color);
    putLine(hudView, row++, "VEHICLE " + hud.vehicle.output + (hud.vehicle.fault ? "  ** FAULT **" : ""),
            hud.vehicle.fault ? kRed : kGray);

    {
        std::ostringstream s;
        s << fmt("CAM %.1f fps", hud.camFps);
        if (!hud.aiEnabled) s << "   AI off";
        else if (hud.aiFailed) s << "   AI FAILED (model load/run)";
        else if (!hud.aiReady) s << "   AI loading...";
        else {
            s << fmt2("   AI %.1f fps %.0f ms", hud.aiFps, hud.aiMs);
            if (hud.aiLatencyMs >= 0) s << fmt("  lat %.0f ms", hud.aiLatencyMs);
            s << "   persons " << hud.persons;
        }
        putLine(hudView, row++, s.str(), hud.aiFailed ? kRed : kWhite);
    }
    {
        std::ostringstream s;
        cv::Scalar c = kWhite;
        if (!hud.gpsEnabled) { s << "GPS off (--gps phone|serial)"; c = kGray; }
        else if (hud.gps.valid && hud.gpsAgeS >= 0 && hud.gpsAgeS < 3.0) {
            s << "GPS FIX";
            if (hud.gps.satellites >= 0) s << " sats " << hud.gps.satellites;
            if (hud.gps.hdop >= 0) s << fmt(" hdop %.1f", hud.gps.hdop);
            if (hud.gps.quality >= 0) s << " q" << hud.gps.quality;
            s << fmt("  age %.1fs", hud.gpsAgeS);
            c = kGreen;
        } else {
            s << (hud.gpsStats.connected ? "GPS no fix / stale" : "GPS not connected") << "  (" << hud.gpsDescription << ")";
            c = kYellow;
        }
        putLine(hudView, row++, s.str(), c);
    }
    {
        std::ostringstream s;
        if (hud.gps.valid && hud.gpsAgeS >= 0 && hud.gpsAgeS < 3.0) {
            s << fmt2("%.6f %.6f", hud.gps.lat, hud.gps.lon);
            if (hud.speedMps >= 0) s << fmt("   spd %.2f m/s", hud.speedMps) << " (" << hud.speedSource << ")";
            if (hud.gps.hasCourse) s << fmt("  crs %.0f", hud.gps.courseDeg);
        } else if (hud.gpsEnabled) {
            s << "rx " << hud.gpsStats.sentences << " ok / " << hud.gpsStats.badChecksum << " bad";
            if (hud.gpsStats.badChecksum > 10 && hud.gpsStats.sentences == 0) s << "  (check baud rate)";
        }
        putLine(hudView, row++, s.str(), kWhite);
    }
    {
        std::ostringstream s;
        cv::Scalar c = kWhite;
        if (!hud.imuEnabled) { s << "IMU off"; c = kGray; }
        else if (!hud.imuOk) { s << "IMU ERROR (read failing, errors " << hud.imuErrors << ")"; c = kRed; }
        else {
            s << fmt2("IMU hdg %.1f (true %.1f)", hud.headingMag, hud.headingTrue)
              << fmt2("  pitch %.1f roll %.1f", hud.pitch, hud.roll)
              << "  cal S" << hud.cal.sys << " G" << hud.cal.gyro << " A" << hud.cal.accel << " M" << hud.cal.mag;
            if (hud.cal.mag < 3) c = kYellow;     // 자기 보정이 덜 됐으면 heading을 믿기 어렵다
        }
        putLine(hudView, row++, s.str(), c);
    }
    putLine(hudView, row++, hud.recording ? "REC -> " + hud.recordName : "keys: W/S drive  A/D steer  Space stop  X center  +/- speed",
            hud.recording ? kRed : kGray);
    putLine(hudView, row++, hud.notice.empty() ? "P photo  V record  R reset  ESC e-stop  Q quit" : hud.notice,
            hud.notice.empty() ? kGray : kYellow);

    if (mapW > 0) map.copyTo(canvas(cv::Rect(camW, 0, mapW, std::min(map.rows, totalH))));
    return canvas;
}

std::string hudOneLine(const HudData& h) {
    cv::Scalar unused;
    std::ostringstream s;
    s << vehicleState(h, unused) << " | " << fmt("cam %.0ffps", h.camFps);
    if (h.aiEnabled) s << (h.aiFailed ? " | AI FAILED" : fmt2(" | AI %.1ffps %.0fms", h.aiFps, h.aiMs)) << " P" << h.persons;
    if (h.gpsEnabled) {
        if (h.gps.valid && h.gpsAgeS >= 0 && h.gpsAgeS < 3.0) {
            s << " | GPS fix";
            if (h.gps.satellites >= 0) s << " " << h.gps.satellites << "sat";
            if (h.speedMps >= 0) s << fmt(" %.2fm/s", h.speedMps);
        } else {
            s << " | GPS no-fix";
        }
    }
    if (h.imuEnabled) s << (h.imuOk ? fmt(" | hdg %.0f", h.headingTrue) : " | IMU ERR");
    if (!h.notice.empty()) s << " | " << h.notice;
    return s.str();
}
