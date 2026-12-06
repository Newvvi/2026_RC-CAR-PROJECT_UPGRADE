#pragma once
#include <string>

namespace rc::hal {

// Single GPIO output line via the Linux GPIO v2 character-device API.
class GpioLine {
public:
    GpioLine(const std::string& chipPath, unsigned offset, bool initialLevel = false);
    ~GpioLine();
    GpioLine(const GpioLine&) = delete;
    GpioLine& operator=(const GpioLine&) = delete;

    void set(bool level);

private:
    int lineFd_ = -1;
    std::string name_;
};

}  // namespace rc::hal
