#pragma once
// Tiny assertion helpers (no external test framework needed on the Pi).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace test {
inline int& failures() {
    static int n = 0;
    return n;
}
inline int finish(const char* name) {
    if (failures() == 0) std::printf("[PASS] %s\n", name);
    else std::printf("[FAIL] %s: %d check(s) failed\n", name, failures());
    return failures() == 0 ? 0 : 1;
}
}  // namespace test

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::printf("  CHECK failed: %s  (%s:%d)\n", #cond, __FILE__, __LINE__); \
            ++test::failures();                                                       \
        }                                                                             \
    } while (0)

#define CHECK_NEAR(a, b, eps) CHECK(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= (eps))

#define CHECK_EQ_STR(a, b)                                                                                     \
    do {                                                                                                       \
        const std::string _a = (a), _b = (b);                                                                  \
        if (_a != _b) {                                                                                        \
            std::printf("  CHECK failed: %s == %s  (\"%s\" vs \"%s\") (%s:%d)\n", #a, #b, _a.c_str(), _b.c_str(), \
                        __FILE__, __LINE__);                                                                   \
            ++test::failures();                                                                                \
        }                                                                                                      \
    } while (0)
