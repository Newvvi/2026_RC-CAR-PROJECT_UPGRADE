#pragma once
// Gated minimum-cost assignment for the tracker (Kuhn-Munkres with potentials, O(n^2 (m + n))).
// Each row may also stay unassigned at cost `gate` (one dummy column per row), so the result is the optimal
// gated matching: a pair is used only if its cost is below the gate and it lowers the total.
// Fixed capacity (32 rows x 128 columns), no heap allocation.
#include <array>
#include <limits>

namespace rc::perception {

class Hungarian {
public:
    static constexpr int kMaxRows = 32, kMaxCols = 128;
    static constexpr double kForbidden = 1e6;

    // cost(r, c) -> double, for r < rows and c < cols; costs >= gate are never assigned.
    // rowToCol[r] = column or -1. Returns the number of assigned rows.
    template <typename CostFn>
    int solve(int rows, int cols, CostFn&& cost, double gate, std::array<int, kMaxRows>& rowToCol) {
        rowToCol.fill(-1);
        if (rows <= 0 || cols <= 0) return 0;
        if (rows > kMaxRows) rows = kMaxRows;
        if (cols > kMaxCols) cols = kMaxCols;
        const int n = rows, m = cols + rows;   // + one dummy column per row
        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= cols; ++j) {
                const double c = cost(i - 1, j - 1);
                a_[idx(i, j)] = (c < gate) ? c : kForbidden;
            }
            for (int j = cols + 1; j <= m; ++j) a_[idx(i, j)] = (j - cols == i) ? gate : kForbidden;
        }
        constexpr double inf = std::numeric_limits<double>::infinity();
        u_.fill(0.0);
        v_.fill(0.0);
        p_.fill(0);
        way_.fill(0);
        for (int i = 1; i <= n; ++i) {
            p_[0] = i;
            int j0 = 0;
            for (int j = 0; j <= m; ++j) {
                minv_[static_cast<std::size_t>(j)] = inf;
                used_[static_cast<std::size_t>(j)] = false;
            }
            do {
                used_[static_cast<std::size_t>(j0)] = true;
                const int i0 = p_[static_cast<std::size_t>(j0)];
                double delta = inf;
                int j1 = 0;
                for (int j = 1; j <= m; ++j) {
                    if (used_[static_cast<std::size_t>(j)]) continue;
                    const double cur = a_[idx(i0, j)] - u_[static_cast<std::size_t>(i0)] - v_[static_cast<std::size_t>(j)];
                    if (cur < minv_[static_cast<std::size_t>(j)]) {
                        minv_[static_cast<std::size_t>(j)] = cur;
                        way_[static_cast<std::size_t>(j)] = j0;
                    }
                    if (minv_[static_cast<std::size_t>(j)] < delta) {
                        delta = minv_[static_cast<std::size_t>(j)];
                        j1 = j;
                    }
                }
                for (int j = 0; j <= m; ++j) {
                    if (used_[static_cast<std::size_t>(j)]) {
                        u_[static_cast<std::size_t>(p_[static_cast<std::size_t>(j)])] += delta;
                        v_[static_cast<std::size_t>(j)] -= delta;
                    } else {
                        minv_[static_cast<std::size_t>(j)] -= delta;
                    }
                }
                j0 = j1;
            } while (p_[static_cast<std::size_t>(j0)] != 0);
            do {
                const int j1 = way_[static_cast<std::size_t>(j0)];
                p_[static_cast<std::size_t>(j0)] = p_[static_cast<std::size_t>(j1)];
                j0 = j1;
            } while (j0 != 0);
        }
        int assigned = 0;
        for (int j = 1; j <= cols; ++j) {
            const int i = p_[static_cast<std::size_t>(j)];
            if (i > 0 && a_[idx(i, j)] < gate) {
                rowToCol[static_cast<std::size_t>(i - 1)] = j - 1;
                ++assigned;
            }
        }
        return assigned;
    }

private:
    static constexpr int kW = kMaxCols + kMaxRows + 1;   // columns incl. dummies, 1-based
    static constexpr std::size_t idx(int i, int j) { return static_cast<std::size_t>(i) * kW + static_cast<std::size_t>(j); }
    std::array<double, static_cast<std::size_t>(kMaxRows + 1) * kW> a_{};
    std::array<double, kMaxRows + 1> u_{};
    std::array<double, kW> v_{}, minv_{};
    std::array<int, kW> p_{}, way_{};
    std::array<bool, kW> used_{};
};

}  // namespace rc::perception
