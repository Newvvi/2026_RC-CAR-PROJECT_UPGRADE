#include "AppConfig.h"

#include "core/Json.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>

namespace rc {
namespace fs = std::filesystem;
namespace {

std::string resolve(const std::string& base, const std::string& p) {
    if (p.empty()) return p;
    fs::path path(p);
    if (path.is_absolute()) return p;
    return (fs::path(base) / path).lexically_normal().string();
}

int intOrHex(const Json& v, int def) {
    if (v.type() == Json::Type::Number) return v.integer(def);
    if (v.type() == Json::Type::String) {
        const std::string s = v.str();
        char* end = nullptr;
        const long n = std::strtol(s.c_str(), &end, 0);
        if (end != s.c_str()) return static_cast<int>(n);
    }
    return def;
}

std::vector<cv::Point2f> points(const Json& arr, std::vector<cv::Point2f> def) {
    if (!arr.isArray()) return def;
    std::vector<cv::Point2f> out;
    for (const auto& p : arr.items())
        out.emplace_back(static_cast<float>(p.at(0).num()), static_cast<float>(p.at(1).num()));
    return out;
}

ai::ModelSpec parseModel(const std::string& name, const Json& m, const std::string& base) {
    ai::ModelSpec s;
    s.name = name;
    s.path = resolve(base, m["path"].str());
    s.sha256 = m["sha256"].str();
    const Json& in = m["input"];
    s.inputWidth = in["width"].integer(s.inputWidth);
    s.inputHeight = in["height"].integer(s.inputHeight);
    s.inputFromModel = in["from_model"].boolean(s.inputFromModel);
    const Json& pre = m["preprocess"];
    s.letterbox = pre["letterbox"].boolean(s.letterbox);
    s.padValue = pre["pad"].integer(s.padValue);
    s.rgb = pre["color"].str("rgb") != "bgr";
    s.scale = pre["scale"].num(s.scale);
    s.interpolation = pre["interpolation"].str(s.interpolation);
    const Json& post = m["postprocess"];
    s.outputFormat = post["format"].str(s.outputFormat);
    s.boxesOutput = post["boxes"].str(s.boxesOutput);
    s.scoresOutput = post["scores"].str(s.scoresOutput);
    s.confThreshold = static_cast<float>(post["conf"].num(s.confThreshold));
    s.nmsIou = static_cast<float>(post["nms"].num(s.nmsIou));
    s.maxDetections = post["max_det"].integer(s.maxDetections);
    const Json& rt = m["runtime"];
    s.intraThreads = rt["intra_threads"].integer(s.intraThreads);
    s.interThreads = rt["inter_threads"].integer(s.interThreads);
    s.allowSpinning = rt["spin"].boolean(s.allowSpinning);
    s.provider = rt["provider"].str(s.provider);
    return s;
}

}  // namespace

bool loadAppConfig(const std::string& path, AppConfig& c, std::string& error) {
    Json j;
    if (!Json::parseFile(path, j, error)) return false;
    c.configPath = fs::absolute(path).lexically_normal().string();
    c.baseDir = fs::path(c.configPath).parent_path().string();
    const std::string& base = c.baseDir;

    const std::string bus = j["devices"]["i2c_bus"].str("/dev/i2c-1");
    const std::string chip = j["devices"]["gpio_chip"].str("/dev/gpiochip0");

    const Json& g = j["gps"];
    c.gps.enabled = g["enabled"].boolean(c.gps.enabled);
    if (g["candidates"].isArray()) c.gps.candidates = g["candidates"].strings();
    if (g["bauds"].isArray()) {
        c.gps.bauds.clear();
        for (const auto& b : g["bauds"].items()) c.gps.bauds.push_back(b.integer());
    }
    c.gps.probeWindowMs = g["probe_window_ms"].integer(c.gps.probeWindowMs);
    c.gps.scanIntervalMs = g["scan_interval_ms"].integer(c.gps.scanIntervalMs);
    c.gps.candidateCooldownMs = g["candidate_cooldown_ms"].integer(c.gps.candidateCooldownMs);
    c.gps.staleTimeoutMs = g["stale_timeout_ms"].integer(c.gps.staleTimeoutMs);
    c.gps.strictChecksum = g["strict_checksum"].boolean(c.gps.strictChecksum);
    c.gps.maxJumpMps = g["max_jump_mps"].num(c.gps.maxJumpMps);

    const Json& im = j["imu"];
    c.imu.enabled = im["enabled"].boolean(c.imu.enabled);
    c.imu.i2cBus = bus;
    c.imu.address = static_cast<std::uint8_t>(intOrHex(im["address"], c.imu.address));
    c.imu.pollHz = im["poll_hz"].integer(c.imu.pollHz);
    c.imu.magDeclinationDeg = im["mag_declination_deg"].num(c.imu.magDeclinationDeg);
    c.imu.yawOffsetDeg = im["yaw_offset_deg"].num(c.imu.yawOffsetDeg);

    const Json& d = j["drive"];
    c.drive.mode = d["mode"].str(c.drive.mode);
    auto& hat = c.drive.hat;
    hat.i2cBus = bus;
    hat.gpioChip = chip;
    hat.address = static_cast<std::uint8_t>(intOrHex(d["address"], hat.address));
    if (d["direction_lines"].size() == 2) {
        hat.dirLineMotor1 = static_cast<unsigned>(d["direction_lines"].at(0).integer(23));
        hat.dirLineMotor2 = static_cast<unsigned>(d["direction_lines"].at(1).integer(24));
    }
    hat.motorLeftChannel = d["motor_channels"]["left"].integer(hat.motorLeftChannel);
    hat.motorRightChannel = d["motor_channels"]["right"].integer(hat.motorRightChannel);
    hat.steerChannel = d["steer_channel"].integer(hat.steerChannel);
    const Json& mt = d["mount"];
    hat.panChannel = mt["pan_channel"].integer(hat.panChannel);
    hat.tiltChannel = mt["tilt_channel"].integer(hat.tiltChannel);
    hat.panCenter = mt["pan"]["center"].num(hat.panCenter);
    hat.panMin = mt["pan"]["min"].num(hat.panMin);
    hat.panMax = mt["pan"]["max"].num(hat.panMax);
    hat.panReversed = mt["pan"]["reversed"].boolean(hat.panReversed);
    hat.tiltCenter = mt["tilt"]["center"].num(hat.tiltCenter);
    hat.tiltMin = mt["tilt"]["min"].num(hat.tiltMin);
    hat.tiltMax = mt["tilt"]["max"].num(hat.tiltMax);
    hat.tiltReversed = mt["tilt"]["reversed"].boolean(hat.tiltReversed);
    hat.mountStep = mt["step"].num(hat.mountStep);
    hat.panRightSign = mt["pan"]["right_sign"].integer(hat.panRightSign);
    hat.tiltUpSign = mt["tilt"]["up_sign"].integer(hat.tiltUpSign);
    const Json& st = d["steer"];
    auto& v = c.drive.vehicle;
    v.steerCenter = st["center"].num(v.steerCenter);
    v.steerMin = st["min"].num(v.steerMin);
    v.steerMax = st["max"].num(v.steerMax);
    v.steerStep = st["step"].num(v.steerStep);
    hat.steerLimitMin = st["hw_limit_min"].num(hat.steerLimitMin);
    hat.steerLimitMax = st["hw_limit_max"].num(hat.steerLimitMax);
    const Json& sp = d["speed"];
    v.speedSetting = sp["default"].num(v.speedSetting);
    v.speedMin = sp["min"].num(v.speedMin);
    v.speedMax = sp["max"].num(v.speedMax);
    v.speedStep = sp["step"].num(v.speedStep);
    v.leaseMs = d["lease_ms"].integer(v.leaseMs);
    v.heartbeatTimeoutMs = d["heartbeat_timeout_ms"].integer(v.heartbeatTimeoutMs);
    v.accelPctPerSec = d["accel_pct_per_sec"].num(v.accelPctPerSec);
    c.drive.keepAliveMs = d["keepalive_ms"].integer(c.drive.keepAliveMs);
    c.inhibitOnCameraStall = d["inhibit_on_camera_stall"].boolean(c.inhibitOnCameraStall);

    const Json& cam = j["camera"];
    c.camera.source = cam["source"].str(c.camera.source);
    if (c.camera.source.rfind("file:", 0) == 0) c.camera.source = "file:" + resolve(base, c.camera.source.substr(5));
    c.camera.width = cam["width"].integer(c.camera.width);
    c.camera.height = cam["height"].integer(c.camera.height);
    c.camera.fps = cam["fps"].integer(c.camera.fps);
    c.camera.pipeline = cam["pipeline"].str(c.camera.pipeline);
    c.camera.v4l2Index = cam["v4l2_index"].integer(c.camera.v4l2Index);
    c.camera.v4l2Fallback = cam["v4l2_fallback"].boolean(c.camera.v4l2Fallback);
    c.camera.stallMs = cam["stall_ms"].integer(c.camera.stallMs);

    const Json& a = j["ai"];
    c.ai.enabled = a["enabled"].boolean(c.ai.enabled);
    c.ai.retryMs = a["retry_ms"].integer(c.ai.retryMs);
    c.models.clear();
    for (const auto& kv : a["models"].members())
        if (kv.second.isObject()) c.models[kv.first] = parseModel(kv.first, kv.second, base);
    c.activeModel = a["active_model"].str();
    if (!c.activeModel.empty() && c.models.count(c.activeModel)) c.ai.model = c.models[c.activeModel];
    else if (!c.models.empty()) {
        c.activeModel = c.models.begin()->first;
        c.ai.model = c.models.begin()->second;
    }

    const Json& cal = j["calibration"];
    c.calibration.base = cv::Size(cal["base_width"].integer(448), cal["base_height"].integer(336));
    c.calibration.groundPixels = points(cal["ground_pixels"], c.calibration.groundPixels);
    c.calibration.groundMeters = points(cal["ground_meters"], c.calibration.groundMeters);
    c.calibration.mapImage = resolve(base, cal["map_image"].str());
    if (cal["map_nw"].size() == 2) {
        c.calibration.nwLat = cal["map_nw"].at(0).num();
        c.calibration.nwLon = cal["map_nw"].at(1).num();
    }
    if (cal["map_se"].size() == 2) {
        c.calibration.seLat = cal["map_se"].at(0).num();
        c.calibration.seLon = cal["map_se"].at(1).num();
    }

    const Json& ui = j["ui"];
    c.ui.width = ui["width"].integer(c.ui.width);
    c.ui.height = ui["height"].integer(c.ui.height);
    c.ui.repaintHz = ui["repaint_hz"].integer(c.ui.repaintHz);
    c.ui.fullscreen = ui["fullscreen"].boolean(c.ui.fullscreen);
    c.ui.maximized = ui["maximized"].boolean(c.ui.maximized);
    c.ui.latchDrive = ui["drive_mode"].str() != "hold";
    c.ui.idleStopS = ui["idle_stop_s"].num(c.ui.idleStopS);
    return true;
}

std::vector<std::string> sanitizeConfig(AppConfig& c) {
    std::vector<std::string> w;
    auto range = [&](double& lo, double& hi, const char* name) {
        if (!std::isfinite(lo) || !std::isfinite(hi)) {
            w.push_back(std::string(name) + ": non-finite range, using defaults");
            return false;
        }
        if (lo > hi) {
            std::swap(lo, hi);
            w.push_back(std::string(name) + ": min > max, swapped");
        }
        return true;
    };
    auto clampInt = [&](int& v, int lo, int hi, int def, const char* name) {
        if (v < lo || v > hi) {
            w.push_back(std::string(name) + " out of range (" + std::to_string(v) + ") -> " + std::to_string(def));
            v = def;
        }
    };
    auto& v = c.drive.vehicle;
    const VehicleConfig dv;
    if (!range(v.steerMin, v.steerMax, "drive.steer")) { v.steerMin = dv.steerMin; v.steerMax = dv.steerMax; }
    if (!range(v.speedMin, v.speedMax, "drive.speed")) { v.speedMin = dv.speedMin; v.speedMax = dv.speedMax; }
    if (!range(c.drive.hat.steerLimitMin, c.drive.hat.steerLimitMax, "drive.steer.hw_limit")) {
        c.drive.hat.steerLimitMin = -100.0;
        c.drive.hat.steerLimitMax = -50.0;
    }
    v.speedMin = std::clamp(v.speedMin, 0.0, 100.0);
    v.speedMax = std::clamp(v.speedMax, v.speedMin, 100.0);
    if (!std::isfinite(v.steerCenter)) v.steerCenter = dv.steerCenter;
    if (!std::isfinite(v.speedSetting)) v.speedSetting = dv.speedSetting;
    v.steerCenter = std::clamp(v.steerCenter, v.steerMin, v.steerMax);
    v.speedSetting = std::clamp(v.speedSetting, v.speedMin, v.speedMax);
    if (!std::isfinite(v.steerStep) || v.steerStep <= 0) v.steerStep = dv.steerStep;
    if (!std::isfinite(v.speedStep) || v.speedStep <= 0) v.speedStep = dv.speedStep;
    if (!std::isfinite(v.accelPctPerSec) || v.accelPctPerSec < 0) v.accelPctPerSec = 0.0;
    clampInt(v.leaseMs, 0, 5000, dv.leaseMs, "drive.lease_ms");
    clampInt(v.heartbeatTimeoutMs, 100, 5000, dv.heartbeatTimeoutMs, "drive.heartbeat_timeout_ms");
    clampInt(c.drive.keepAliveMs, 100, 60000, 1000, "drive.keepalive_ms");
    {   // camera mount: servo timer channels 0-3, distinct from steering; angles within the physical -90..90
        auto& h = c.drive.hat;
        const hal::RobotHatConfig dh;
        auto axis = [&](double& lo, double& hi, double& ctr, double dlo, double dhi, double dctr, const char* name) {
            lo = std::clamp(std::isfinite(lo) ? lo : dlo, -90.0, 90.0);
            hi = std::clamp(std::isfinite(hi) ? hi : dhi, -90.0, 90.0);
            if (lo >= hi) { w.push_back(std::string("drive.mount.") + name + ": inverted range -> defaults"); lo = dlo; hi = dhi; }
            ctr = std::clamp(std::isfinite(ctr) ? ctr : dctr, lo, hi);
        };
        axis(h.panMin, h.panMax, h.panCenter, dh.panMin, dh.panMax, dh.panCenter, "pan");
        axis(h.tiltMin, h.tiltMax, h.tiltCenter, dh.tiltMin, dh.tiltMax, dh.tiltCenter, "tilt");
        if (h.panChannel < 0 || h.panChannel > 3 || h.panChannel == h.steerChannel) h.panChannel = dh.panChannel;
        if (h.tiltChannel < 0 || h.tiltChannel > 3 || h.tiltChannel == h.steerChannel || h.tiltChannel == h.panChannel) h.tiltChannel = dh.tiltChannel;
        if (!std::isfinite(h.mountStep) || h.mountStep <= 0) h.mountStep = dh.mountStep;
        h.panRightSign = h.panRightSign < 0 ? -1 : 1;
        h.tiltUpSign = h.tiltUpSign < 0 ? -1 : 1;
    }
    if (!std::isfinite(c.ui.idleStopS) || c.ui.idleStopS < 0) c.ui.idleStopS = 15.0;

    clampInt(c.camera.width, 16, 4096, 448, "camera.width");
    clampInt(c.camera.height, 16, 4096, 336, "camera.height");
    clampInt(c.camera.fps, 1, 120, 30, "camera.fps");
    clampInt(c.camera.stallMs, 200, 60000, 1500, "camera.stall_ms");

    clampInt(c.gps.scanIntervalMs, 200, 60000, 2000, "gps.scan_interval_ms");
    clampInt(c.gps.staleTimeoutMs, 500, 60000, 3000, "gps.stale_timeout_ms");
    clampInt(c.gps.probeWindowMs, 100, 10000, 1200, "gps.probe_window_ms");
    clampInt(c.gps.candidateCooldownMs, 0, 600000, 10000, "gps.candidate_cooldown_ms");
    if (c.gps.bauds.empty()) c.gps.bauds = {9600, 38400, 115200};

    clampInt(c.imu.pollHz, 1, 200, 50, "imu.poll_hz");
    clampInt(c.ai.retryMs, 100, 600000, 5000, "ai.retry_ms");
    for (auto* m : {&c.ai.model}) {
        clampInt(m->maxDetections, 1, 10000, 100, "ai.max_det");
        clampInt(m->intraThreads, 1, 16, 2, "ai.intra_threads");
        clampInt(m->inputWidth, 16, 4096, 448, "ai.input.width");
        clampInt(m->inputHeight, 16, 4096, 336, "ai.input.height");
    }
    return w;
}

bool selectModel(AppConfig& cfg, const std::string& name, std::string& error) {
    const auto it = cfg.models.find(name);
    if (it == cfg.models.end()) {
        error = "unknown model '" + name + "'";
        return false;
    }
    cfg.activeModel = name;
    cfg.ai.model = it->second;
    return true;
}

std::string findDefaultConfig(const char* argv0) {
    if (const char* env = std::getenv("RC_CONFIG")) return env;
    std::error_code ec;
    if (fs::exists("config/config.json", ec)) return "config/config.json";
    if (argv0) {
        const fs::path exe = fs::weakly_canonical(fs::path(argv0), ec);
        for (const fs::path& cand : {exe.parent_path() / ".." / "config" / "config.json",
                                     exe.parent_path() / ".." / ".." / "config" / "config.json"})
            if (fs::exists(cand, ec)) return cand.lexically_normal().string();
    }
    return "config/config.json";
}

}  // namespace rc
