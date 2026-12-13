#pragma once
// config.json -> typed configuration for every service. Missing keys keep their defaults.
#include "PfcLoop.h"
#include "ai/AiService.h"
#include "devices/CameraService.h"
#include "devices/DriveService.h"
#include "devices/ImuService.h"
#include "gps/GpsService.h"
#include "rt/CpuAffinity.h"
#include "telemetry/TelemetryWriter.h"

#include <map>
#include <string>
#include <vector>

namespace rc {

struct CalibrationConfig {
    cv::Size base{448, 336};
    std::vector<cv::Point2f> groundPixels{{133, 259}, {315, 259}, {189, 147}, {259, 147}};
    std::vector<cv::Point2f> groundMeters{{1.f, -0.5f}, {1.f, 0.5f}, {3.f, -0.5f}, {3.f, 0.5f}};
    std::string mapImage;   // absolute
    double nwLat = 37.587197, nwLon = 127.097464, seLat = 37.586367, seLon = 127.098331;
};

struct UiConfig {
    int width = 1280, height = 720, repaintHz = 15;
    bool fullscreen = false;
    bool maximized = true;    // fill the screen (the layout adapts to any window size / aspect)
    double idleStopS = 15.0;  // latch mode: stop after this long without any UI input (VNC dropped); 0 = off
    bool latchDrive = true;   // W/S toggles a continuous run until Space/STOP (false: hold to drive)
};

struct AppConfig {
    std::string configPath, baseDir;
    gps::GpsConfig gps;
    ImuConfig imu;
    DriveConfig drive;
    bool inhibitOnCameraStall = true;
    CameraConfig camera;
    ai::AiConfig ai;                          // ai.model = active model
    std::map<std::string, ai::ModelSpec> models;
    std::string activeModel;
    CalibrationConfig calibration;
    UiConfig ui;
    // V3 (ARCHITECTURE_V3 appendix A). Every key is optional and the defaults keep the V2 behaviour
    // (policy MANUAL, ROI off, CSV and recording off).
    rt::RuntimeConfig runtime;
    int poolSlots = 6;                        // camera.pool_slots
    PfcConfig pfc;                            // tracker, fusion, control
    telemetry::TelemetryConfig telemetry;
};

// V3 command-line options shared by rc_headless and rc_qt.
struct V3Options {
    std::string policy;                       // --policy MANUAL|SAFETY_STOP
    bool noPin = false;                       // --no-pin: no core pinning (V2 scheduling)
    bool roi = false;                         // --roi: ROI zoom on (camera 640x480 when at the default size)
    bool record = false, csv = false;         // --record, --csv: start recording / CSV logging
    bool noPfc = false;                       // --no-pfc: no perception-fusion-control loop at all
};
// Consumes argv[i] (and its value) when it is a V3 option; err is set for a bad or missing value.
bool parseV3Option(int argc, char** argv, int& i, V3Options& o, std::string& err);
bool applyV3Options(AppConfig& cfg, const V3Options& o, std::string& err);
// "MANUAL", "SAFETY_STOP", "PERSON_FOLLOW" (any case, '-' or '_'); false when unknown.
bool parsePolicyName(const std::string& s, fusion::PolicyMode& out);
const char* v3Usage();

// Returns false (with error) only for unreadable/invalid JSON. Unknown keys are ignored.
bool loadAppConfig(const std::string& path, AppConfig& out, std::string& error);

// Clamps/repairs unsafe values (inverted ranges, zero intervals, bad camera size). Returns warnings.
std::vector<std::string> sanitizeConfig(AppConfig& cfg);

// Selects models[name] as the active AI model.
bool selectModel(AppConfig& cfg, const std::string& name, std::string& error);

// Default search order: $RC_CONFIG, ./config/config.json, <exe>/../config/config.json
std::string findDefaultConfig(const char* argv0);

}  // namespace rc
