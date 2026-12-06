#include "TestUtil.h"
#include "app/AppConfig.h"
#include "core/Json.h"

#include <filesystem>
#include <fstream>

int main() {
    using rc::Json;
    Json j;
    std::string err;
    CHECK(Json::parse(R"({ // comment
        "a": 1.5, "b": [1, 2, "x"], "c": {"d": true, "e": null}, "s": "q\"é\n" })", j, err));
    CHECK_NEAR(j["a"].num(), 1.5, 1e-9);
    CHECK(j["b"].size() == 3);
    CHECK_EQ_STR(j["b"].at(2).str(), "x");
    CHECK(j["c"]["d"].boolean());
    CHECK(j["c"]["e"].isNull());
    CHECK(j["missing"]["deep"].integer(7) == 7);
    CHECK_EQ_STR(j["s"].str(), "q\"\xC3\xA9\n");
    CHECK(!Json::parse("{\"a\": }", j, err));
    CHECK(!Json::parse("[1, 2", j, err));
    CHECK(!Json::parse("{} x", j, err));
    CHECK(!Json::parse("[nan]", j, err));          // strtod would accept these
    CHECK(!Json::parse("[inf]", j, err));
    CHECK(!Json::parse("[0x10]", j, err));
    CHECK(!Json::parse("[1e999]", j, err));
    CHECK(Json::parse("[3e9]", j, err) && j.at(0).integer(-1) == -1);   // out of int range -> default

    // Unsafe values are repaired.
    {
        rc::AppConfig bad;
        bad.drive.vehicle.steerMin = 10;
        bad.drive.vehicle.steerMax = -10;
        bad.drive.vehicle.speedSetting = 500;
        bad.camera.width = -5;
        bad.gps.scanIntervalMs = 0;
        const auto warnings = rc::sanitizeConfig(bad);
        CHECK(!warnings.empty());
        CHECK(bad.drive.vehicle.steerMin < bad.drive.vehicle.steerMax);
        CHECK(bad.drive.vehicle.speedSetting <= bad.drive.vehicle.speedMax);
        CHECK(bad.camera.width == 448);
        CHECK(bad.gps.scanIntervalMs >= 200);
        rc::AppConfig good;
        CHECK(rc::sanitizeConfig(good).empty());
    }

    // The shipped config parses and resolves relative paths.
    rc::AppConfig cfg;
    const std::string path = std::string(RC_SOURCE_DIR) + "/config/config.json";
    CHECK(rc::loadAppConfig(path, cfg, err));
    if (!err.empty()) std::printf("  %s\n", err.c_str());
    CHECK(cfg.imu.address == 0x28);
    CHECK(cfg.drive.hat.address == 0x14);
    CHECK(cfg.gps.candidates.size() == 3);
    CHECK_EQ_STR(cfg.activeModel, "s1_hn2_320");
    CHECK(cfg.ai.model.letterbox);
    CHECK(cfg.ai.model.padValue == 114);
    CHECK(std::filesystem::path(cfg.ai.model.path).is_absolute());
    CHECK(cfg.calibration.groundPixels.size() == 4);
    CHECK_NEAR(cfg.calibration.groundPixels[0].x, 133.0, 1e-6);
    CHECK(cfg.ai.model.inputWidth == 320);
    CHECK(rc::selectModel(cfg, "r33_576", err));
    CHECK(cfg.ai.model.inputWidth == 576);
    CHECK(!rc::selectModel(cfg, "nope", err));
    return test::finish("test_json");
}
