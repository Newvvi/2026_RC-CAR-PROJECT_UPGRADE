#include "GpioLine.h"

#include "HalError.h"

#include <cstring>
#include <fcntl.h>
#include <linux/gpio.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace rc::hal {

GpioLine::GpioLine(const std::string& chipPath, unsigned offset, bool initialLevel)
    : name_(chipPath + ":" + std::to_string(offset)) {
    const int chipFd = ::open(chipPath.c_str(), O_RDONLY | O_CLOEXEC);
    if (chipFd < 0) throwErrno("open " + chipPath);

    gpio_v2_line_request req{};
    req.offsets[0] = offset;
    req.num_lines = 1;
    req.config.flags = GPIO_V2_LINE_FLAG_OUTPUT;
    // Set the initial level atomically with the request (no glitch).
    req.config.num_attrs = 1;
    req.config.attrs[0].attr.id = GPIO_V2_LINE_ATTR_ID_OUTPUT_VALUES;
    req.config.attrs[0].attr.values = initialLevel ? 1 : 0;
    req.config.attrs[0].mask = 1;
    std::strncpy(req.consumer, "rc_car_v2", sizeof(req.consumer) - 1);

    const int r = ::ioctl(chipFd, GPIO_V2_GET_LINE_IOCTL, &req);
    const int err = errno;
    ::close(chipFd);  // the line fd stays valid on its own
    if (r < 0) throw HalError("request GPIO " + name_, err);
    lineFd_ = req.fd;
}

GpioLine::~GpioLine() {
    if (lineFd_ >= 0) ::close(lineFd_);
}

void GpioLine::set(bool level) {
    gpio_v2_line_values v{};
    v.mask = 1;
    v.bits = level ? 1 : 0;
    if (::ioctl(lineFd_, GPIO_V2_LINE_SET_VALUES_IOCTL, &v) < 0) throwErrno("set GPIO " + name_);
}

}  // namespace rc::hal
