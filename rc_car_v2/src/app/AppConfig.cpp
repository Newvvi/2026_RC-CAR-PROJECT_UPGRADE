#include "AppConfig.h"

#include "core/Json.h"

#include <algorithm>
#include <cctype>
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

ai::ModelSpec parseModel(const std::string& name, const Json& m, const std::string& base, float defThrLow) {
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
    // V3: two thresholds (ByteTrack), model card, output contract
    s.opThr = static_cast<float>(post["op_thr"].num(s.opThr));
    s.thrLow = static_cast<float>(post["thr_low"].num(defThrLow));
    s.cardPath = resolve(base, m["card"].str());
    s.expectedN = m["expected_n"].integer(s.expectedN);
    if (m["strides"].isArray()) {
        s.strides.clear();
        for (const auto& x : m["strides"].items()) s.strides.push_back(x.integer());
    }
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
    const float thrLow = static_cast<float>(a["thr_low"].num(0.10));
    c.models.clear();
    for (const auto& kv : a["models"].members())
        if (kv.second.isObject()) c.models[kv.first] = parseModel(kv.first, kv.second, base, thrLow);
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

    // ---- V3 (ARCHITECTURE_V3 appendix A)
    const Json& rtj = j["runtime"];
    c.runtime.pin = rtj["pin"].boolean(c.runtime.pin);
    c.runtime.ioCore = rtj["io_core"].integer(c.runtime.ioCore);
    c.runtime.aiCore = rtj["ai_core"].integer(c.runtime.aiCore);
    if (rtj["ort_worker_cores"].isArray()) {
        c.runtime.ortWorkerCores.clear();
        for (const auto& x : rtj["ort_worker_cores"].items()) c.runtime.ortWorkerCores.push_back(x.integer(-1));
    }
    const Json& prio = rtj["rt"];
    c.runtime.rt.watchdog = prio["watchdog"].integer(c.runtime.rt.watchdog);
    c.runtime.rt.drive = prio["drive"].integer(c.runtime.rt.drive);
    c.runtime.rt.pfc = prio["pfc"].integer(c.runtime.rt.pfc);
    c.runtime.rt.imu = prio["imu"].integer(c.runtime.rt.imu);
    c.runtime.rt.capture = prio["capture"].integer(c.runtime.rt.capture);

    const std::string format = cam["format"].str(c.camera.bgrDirect ? "BGR" : "NV12");
    c.camera.bgrDirect = format == "BGR" || format == "bgr";
    c.poolSlots = cam["pool_slots"].integer(c.poolSlots);
    const double fx = cam["fx_px"].num(0.0);   // at 448 px width; 0 = default
    if (fx > 0.0) c.pfc.fxAt448 = static_cast<float>(fx);

    c.ai.fastPath = a["fast_path"].boolean(c.ai.fastPath);
    c.ai.asyncLoad = a["async_load"].boolean(c.ai.asyncLoad);
    c.ai.warmupRuns = a["warmup_runs"].integer(c.ai.warmupRuns);
    const Json& roi = a["roi"];
    c.ai.roi.enabled = roi["mode"].str(c.ai.roi.enabled ? "on" : "off") != "off";
    if (roi["pattern"].isArray()) {
        c.ai.roi.pattern.clear();
        for (const auto& x : roi["pattern"].items()) c.ai.roi.pattern.push_back(x.integer() != 0 ? 1 : 0);
    }
    c.ai.roi.maxFullGapMs = roi["max_full_gap_ms"].integer(c.ai.roi.maxFullGapMs);
    c.ai.roi.focusTimeoutMs = roi["focus_timeout_ms"].integer(c.ai.roi.focusTimeoutMs);
    c.ai.roi.margin = static_cast<float>(roi["margin"].num(c.ai.roi.margin));
    c.ai.roi.maxCoverage = static_cast<float>(roi["max_coverage"].num(c.ai.roi.maxCoverage));

    c.imu.yawRateSign = im["yaw_rate_sign"].num(c.imu.yawRateSign) < 0.0 ? -1.0 : 1.0;
    c.imu.forwardAxis = im["forward_axis"].str(c.imu.forwardAxis);

    auto& p = c.pfc;
    const Json& tr = j["tracker"];
    p.tracker.nInit = tr["n_init"].integer(p.tracker.nInit);
    p.tracker.maxAgeMs = tr["max_age_ms"].integer(p.tracker.maxAgeMs);
    p.tracker.matchIou = static_cast<float>(tr["iou_high"].num(p.tracker.matchIou));
    p.tracker.lowIou = static_cast<float>(tr["iou_low"].num(p.tracker.lowIou));
    p.tracker.newTrackMargin = static_cast<float>(tr["new_track_margin"].num(p.tracker.newTrackMargin));
    p.tracker.freshMs = tr["control_fresh_ms"].integer(p.tracker.freshMs);
    p.tracker.smallBoxPx = static_cast<float>(tr["small_box_px"].num(p.tracker.smallBoxPx));
    p.tracker.noise.stdPosProcess = tr["kalman_pos_process"].num(p.tracker.noise.stdPosProcess);
    p.footSigmaK = tr["foot_sigma_k"].num(p.footSigmaK);

    const Json& fu = j["fusion"];
    c.imu.pollHz = fu["imu_rate_hz"].integer(c.imu.pollHz);
    c.imu.forwardAxis = fu["lia_axis"].str(c.imu.forwardAxis);
    p.ego.deadbandPct = fu["speed_model"]["deadband_pct"].num(v.speedMin);
    p.ego.mpsPerPct = fu["speed_model"]["mps_per_pct"].num(p.ego.mpsPerPct);
    p.ego.zuptHoldMs = fu["zupt"]["cmd_zero_ms"].integer(p.ego.zuptHoldMs);
    p.ego.zuptGyroDps = fu["zupt"]["gyro_dps"].num(p.ego.zuptGyroDps);
    p.ego.gpsMinSpeed = fu["gps_speed_min_mps"].num(p.ego.gpsMinSpeed);

    const Json& ct = j["control"];
    p.enabled = ct["enabled"].boolean(p.enabled);
    p.rateHz = ct["rate_hz"].integer(p.rateHz);
    if (!parsePolicyName(ct["default_policy"].str("MANUAL"), p.startPolicy)) p.startPolicy = fusion::PolicyMode::Manual;
    p.policy.uncalibratedCapPct = ct["uncalibrated_cap_pct"].num(p.policy.uncalibratedCapPct);
    p.heartbeatTimeoutMs = ct["heartbeat_ms"].integer(p.heartbeatTimeoutMs);
    const Json& fo = ct["follow"];
    p.gap.followDist = fo["distance_m"].num(p.gap.followDist);
    p.gap.stopDist = fo["stop_distance_m"].num(p.gap.stopDist);
    p.gap.capPct = fo["max_speed_pct"].num(p.gap.capPct);
    p.gap.kp = fo["kp"].num(p.gap.kp);
    p.gap.kd = fo["kd"].num(p.gap.kd);
    p.gap.ki = fo["ki"].num(p.gap.ki);
    p.gap.accelPctPerS = fo["accel_pct_per_s"].num(p.gap.accelPctPerS);
    p.policy.targetLostMs = fo["lost_timeout_ms"].num(p.policy.targetLostMs);
    p.policy.perceptionStaleMs = fo["perception_stale_ms"].num(p.policy.perceptionStaleMs);
    p.waitDecelPctPerS = fo["wait_decel_pct_per_s"].num(p.waitDecelPctPerS);
    p.deadmanLeaseMs = fo["deadman_lease_ms"].integer(p.deadmanLeaseMs);
    p.lockHalfWidth = static_cast<float>(fo["lock_half_width_m"].num(p.lockHalfWidth));
    p.lockMaxRange = static_cast<float>(fo["lock_max_range_m"].num(p.lockMaxRange));
    const Json& ae = ct["aeb"];
    p.aeb.corridorHalfWidth = static_cast<float>(ae["corridor_half_width_m"].num(p.aeb.corridorHalfWidth));
    p.aeb.corridorLength = static_cast<float>(ae["max_range_m"].num(p.aeb.corridorLength));
    p.aeb.ttcMin = static_cast<float>(ae["ttc_s"].num(p.aeb.ttcMin));
    p.aeb.decel = static_cast<float>(ae["decel_mps2"].num(p.aeb.decel));
    p.aeb.reactionS = static_cast<float>(ae["t_react_s"].num(p.aeb.reactionS));
    p.aeb.margin = static_cast<float>(ae["margin_m"].num(p.aeb.margin));
    p.aeb.releaseClearS = static_cast<float>(ae["clear_s"].num(p.aeb.releaseClearS));
    p.aeb.closingMin = static_cast<float>(ae["closing_min_mps"].num(p.aeb.closingMin));
    p.aeb.fastRange = static_cast<float>(ae["fast_range_m"].num(p.aeb.fastRange));
    const Json& sr = ct["steer"];
    p.pursuit.wheelbase = sr["wheelbase_m"].num(p.pursuit.wheelbase);
    p.pursuit.gainDegPerRad = sr["gain_deg_per_rad"].num(p.pursuit.gainDegPerRad);
    p.pursuit.slewDegPerS = sr["slew_deg_per_s"].num(p.pursuit.slewDegPerS);
    p.pursuit.minDist = sr["min_dist_m"].num(p.pursuit.minDist);

    const Json& tl = j["telemetry"];
    c.telemetry.csvHz = tl["csv_hz"].integer(c.telemetry.csvHz);
    c.telemetry.dir = tl["dir"].str(c.telemetry.dir);
    c.telemetry.csv = tl["csv"].boolean(c.telemetry.csv);
    c.telemetry.recordVideo = tl["record_video"].boolean(c.telemetry.recordVideo);
    c.telemetry.video.bitrate = tl["video_bitrate"].integer(c.telemetry.video.bitrate);
    c.telemetry.video.encoder = tl["video_encoder"].str(c.telemetry.video.encoder);
    const int rotateMb = tl["rotate_mb"].integer(50);
    c.telemetry.rotateBytes = static_cast<std::size_t>(std::max(1, rotateMb)) << 20;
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
        for (int ch = 0; ch <= 3 && (h.tiltChannel == h.steerChannel || h.tiltChannel == h.panChannel); ++ch)
            h.tiltChannel = ch;   // the default can still clash with a configured pan channel: take the first free one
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

    // ---- V3
    auto inRange = [&](double& x, double lo, double hi, double def, const char* name) {
        if (std::isfinite(x) && x >= lo && x <= hi) return;
        w.push_back(std::string(name) + " out of range -> " + std::to_string(def));
        x = def;
    };
    auto inRangeF = [&](float& x, double lo, double hi, double def, const char* name) {
        double d = x;
        inRange(d, lo, hi, def, name);
        x = static_cast<float>(d);
    };
    auto& p = c.pfc;
    clampInt(c.poolSlots, 3, 16, 6, "camera.pool_slots");
    clampInt(c.ai.warmupRuns, 0, 20, 2, "ai.warmup_runs");
    clampInt(c.ai.roi.maxFullGapMs, 0, 2000, 150, "ai.roi.max_full_gap_ms");
    clampInt(c.ai.roi.focusTimeoutMs, 0, 5000, 300, "ai.roi.focus_timeout_ms");
    inRangeF(c.ai.roi.margin, 0.0, 2.0, 0.35, "ai.roi.margin");
    inRangeF(c.ai.roi.maxCoverage, 0.05, 1.0, 0.8, "ai.roi.max_coverage");
    if (c.ai.roi.enabled && c.camera.width == 448 && c.camera.height == 336) {   // D4: 640x480 only with ROI
        c.camera.width = 640;
        c.camera.height = 480;
        w.push_back("ai.roi on: camera 448x336 -> 640x480");
    }
    clampInt(p.rateHz, 10, 200, 50, "control.rate_hz");
    clampInt(p.heartbeatTimeoutMs, 60, 2000, 250, "control.heartbeat_ms");
    clampInt(p.deadmanLeaseMs, 100, 2000, 400, "control.follow.deadman_lease_ms");
    if (p.startPolicy == fusion::PolicyMode::PersonFollow) {
        p.startPolicy = fusion::PolicyMode::Manual;
        w.push_back("control.default_policy: PERSON_FOLLOW is never a start mode -> MANUAL");
    }
    inRangeF(p.fxAt448, 50.0, 2000.0, 227.5, "camera.fx_px");
    clampInt(p.tracker.nInit, 1, 10, 2, "tracker.n_init");
    clampInt(p.tracker.maxAgeMs, 100, 5000, 700, "tracker.max_age_ms");
    clampInt(p.tracker.freshMs, 50, 2000, 300, "tracker.control_fresh_ms");
    inRangeF(p.tracker.matchIou, 0.01, 0.99, 0.2, "tracker.iou_high");
    inRangeF(p.tracker.lowIou, 0.01, 0.99, 0.5, "tracker.iou_low");
    inRangeF(p.tracker.newTrackMargin, 0.0, 0.5, 0.05, "tracker.new_track_margin");
    inRangeF(p.tracker.smallBoxPx, 0.0, 500.0, 40.0, "tracker.small_box_px");
    inRange(p.tracker.noise.stdPosProcess, 0.001, 0.2, 1.0 / 40.0, "tracker.kalman_pos_process");
    inRange(p.footSigmaK, 0.1, 10.0, 1.4826, "tracker.foot_sigma_k");
    inRange(p.ego.deadbandPct, 0.0, 100.0, v.speedMin, "fusion.speed_model.deadband_pct");
    inRange(p.ego.mpsPerPct, 0.0, 1.0, 0.0, "fusion.speed_model.mps_per_pct");
    clampInt(p.ego.zuptHoldMs, 50, 5000, 300, "fusion.zupt.cmd_zero_ms");
    inRange(p.ego.zuptGyroDps, 0.0, 90.0, 2.0, "fusion.zupt.gyro_dps");
    inRange(p.ego.gpsMinSpeed, 0.0, 10.0, 0.5, "fusion.gps_speed_min_mps");
    inRange(p.gap.stopDist, 0.2, 10.0, 0.8, "control.follow.stop_distance_m");
    inRange(p.gap.followDist, 0.3, 20.0, 1.5, "control.follow.distance_m");
    if (p.gap.followDist < p.gap.stopDist + 0.1) {
        p.gap.followDist = p.gap.stopDist + 0.7;
        w.push_back("control.follow.distance_m <= stop_distance_m -> " + std::to_string(p.gap.followDist));
    }
    inRange(p.gap.capPct, 0.0, 100.0, 35.0, "control.follow.max_speed_pct");
    p.gap.capPct = std::min(p.gap.capPct, v.speedMax);
    inRange(p.gap.kp, 0.0, 200.0, 20.0, "control.follow.kp");
    inRange(p.gap.kd, 0.0, 200.0, 8.0, "control.follow.kd");
    inRange(p.gap.ki, 0.0, 50.0, 0.0, "control.follow.ki");
    inRange(p.gap.accelPctPerS, 1.0, 500.0, 40.0, "control.follow.accel_pct_per_s");
    p.gap.minPct = std::min(p.ego.deadbandPct, p.gap.capPct);
    inRange(p.policy.targetLostMs, 100.0, 5000.0, 500.0, "control.follow.lost_timeout_ms");
    inRange(p.policy.perceptionStaleMs, 50.0, 2000.0, 300.0, "control.follow.perception_stale_ms");
    if (!std::isfinite(p.policy.uncalibratedCapPct)) p.policy.uncalibratedCapPct = 30.0;
    p.policy.uncalibratedCapPct = std::min(p.policy.uncalibratedCapPct, v.speedMax);   // < 0 = no cap
    inRange(p.waitDecelPctPerS, 1.0, 1000.0, 60.0, "control.follow.wait_decel_pct_per_s");
    inRangeF(p.lockHalfWidth, 0.1, 5.0, 1.0, "control.follow.lock_half_width_m");
    inRangeF(p.lockMaxRange, 1.0, 30.0, 8.0, "control.follow.lock_max_range_m");
    inRangeF(p.aeb.corridorHalfWidth, 0.05, 2.0, 0.25, "control.aeb.corridor_half_width_m");
    inRangeF(p.aeb.corridorLength, 0.5, 20.0, 4.0, "control.aeb.max_range_m");
    inRangeF(p.aeb.ttcMin, 0.0, 5.0, 1.0, "control.aeb.ttc_s");
    inRangeF(p.aeb.decel, 0.2, 10.0, 1.5, "control.aeb.decel_mps2");
    inRangeF(p.aeb.reactionS, 0.0, 2.0, 0.2, "control.aeb.t_react_s");
    inRangeF(p.aeb.margin, 0.0, 3.0, 0.3, "control.aeb.margin_m");
    inRangeF(p.aeb.releaseClearS, 0.0, 10.0, 1.0, "control.aeb.clear_s");
    inRangeF(p.aeb.closingMin, 0.0, 5.0, 0.2, "control.aeb.closing_min_mps");
    inRangeF(p.aeb.fastRange, 0.0, 5.0, 1.0, "control.aeb.fast_range_m");
    inRange(p.pursuit.wheelbase, 0.0, 2.0, 0.0, "control.steer.wheelbase_m");
    inRange(p.pursuit.gainDegPerRad, 1.0, 500.0, 57.29578, "control.steer.gain_deg_per_rad");
    inRange(p.pursuit.slewDegPerS, 1.0, 2000.0, 120.0, "control.steer.slew_deg_per_s");
    inRange(p.pursuit.minDist, 0.0, 5.0, 0.3, "control.steer.min_dist_m");
    // the autonomy uses the same servo limits as the keys
    p.pursuit.center = p.shaper.steerCenter = v.steerCenter;
    p.pursuit.minDeg = p.shaper.steerMin = v.steerMin;
    p.pursuit.maxDeg = p.shaper.steerMax = v.steerMax;
    p.shaper.speedCapPct = p.gap.capPct;
    clampInt(c.telemetry.csvHz, 1, 30, 10, "telemetry.csv_hz");
    clampInt(c.telemetry.video.bitrate, 100000, 50000000, 2000000, "telemetry.video_bitrate");
    c.telemetry.video.fps = c.camera.fps;
    return w;
}

bool parsePolicyName(const std::string& s, fusion::PolicyMode& out) {
    std::string k;
    for (const char ch : s) k.push_back(ch == '-' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    if (k == "MANUAL") out = fusion::PolicyMode::Manual;
    else if (k == "SAFETY_STOP" || k == "SAFETY") out = fusion::PolicyMode::SafetyStop;
    else if (k == "PERSON_FOLLOW" || k == "FOLLOW") out = fusion::PolicyMode::PersonFollow;
    else return false;
    return true;
}

const char* v3Usage() {
    return "  V3: [--policy MANUAL|SAFETY_STOP] [--no-pin] [--roi] [--record] [--csv] [--no-pfc]";
}

bool parseV3Option(int argc, char** argv, int& i, V3Options& o, std::string& err) {
    const std::string a = argv[i];
    if (a == "--policy") {
        if (i + 1 >= argc) err = "missing value for --policy";
        else o.policy = argv[++i];
    } else if (a == "--no-pin") {
        o.noPin = true;
    } else if (a == "--roi") {
        o.roi = true;
    } else if (a == "--record") {
        o.record = true;
    } else if (a == "--csv") {
        o.csv = true;
    } else if (a == "--no-pfc") {
        o.noPfc = true;
    } else {
        return false;
    }
    return true;
}

bool applyV3Options(AppConfig& cfg, const V3Options& o, std::string& err) {
    if (!o.policy.empty()) {
        fusion::PolicyMode m = fusion::PolicyMode::Manual;
        if (!parsePolicyName(o.policy, m)) {
            err = "unknown policy '" + o.policy + "' (MANUAL | SAFETY_STOP)";
            return false;
        }
        if (m == fusion::PolicyMode::PersonFollow) {
            err = "PERSON_FOLLOW is not a start policy: lock a target in the UI and hold F";
            return false;
        }
        cfg.pfc.startPolicy = m;
    }
    if (o.noPin) cfg.runtime.pin = false;
    if (o.roi) cfg.ai.roi.enabled = true;
    if (o.record) cfg.telemetry.recordVideo = true;
    if (o.csv) cfg.telemetry.csv = true;
    if (o.noPfc) cfg.pfc.enabled = false;
    return true;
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
