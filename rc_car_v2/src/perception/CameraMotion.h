#pragma once
// Camera-yaw compensation for the tracker (ARCHITECTURE_V3 §6.2): when the car turns right by dPsi (clockwise),
// a static scene point moves left in the image by about fx * dPsi pixels.
// fx defaults to 227.5 px at 448 px width (from the calibration homography) and scales with the frame width;
// Step 3 self-calibrates it (gyro integral vs image phase correlation) into camera.fx_px.
#include "fusion/MotionTypes.h"

#include <cstdint>

namespace rc::perception {

class CameraMotion {
public:
    explicit CameraMotion(float fxAt448 = 227.5f) : fx448_(fxAt448) {}
    void setFx(float fxAt448) { fx448_ = fxAt448; }
    float fx(int frameW) const { return fx448_ * static_cast<float>(frameW) / 448.f; }
    float shiftU(float dPsiCw, int frameW) const { return -fx(frameW) * dPsiCw; }
    // Shift between two frame times from the gyro history; false (du = 0) without usable gyro data.
    bool shiftBetween(const fusion::ImuHistory& h, std::int64_t t0Ns, std::int64_t t1Ns, int frameW, float& du) const {
        float dPsi = 0.f;
        du = 0.f;
        if (t0Ns <= 0 || !fusion::integrateYaw(h, t0Ns, t1Ns, dPsi)) return false;
        du = shiftU(dPsi, frameW);
        return true;
    }

private:
    float fx448_;
};

}  // namespace rc::perception
