#include "support_grid.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

SupportGrid::SupportGrid(const std::string& path) {
    std::ifstream input(path);
    std::string magic;
    if (!(input >> magic >> nx_ >> ny_ >> x0_ >> y0_ >> spacing_) ||
        magic != "SUPPORT_GRID_V1" || nx_ < 2 || ny_ < 2 ||
        !std::isfinite(spacing_) || spacing_ <= 0 ||
        !std::isfinite(x0_ + (nx_-1)*spacing_) || !std::isfinite(y0_ + (ny_-1)*spacing_))
        throw std::runtime_error("Invalid support grid header: " + path);

    double max_dx = 0, max_dy = 0;
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            double h, m;
            if (!(input >> h >> m) || !std::isfinite(h) || !std::isfinite(m))
                throw std::runtime_error("Invalid support grid sample: " + path);
            if ((i == 0 || j == 0 || i == nx_-1 || j == ny_-1) && m >= 0)
                throw std::runtime_error("Support grid needs a negative border: " + path);
            if (i) max_dx = std::max(max_dx, std::abs(m - margins_.back()) / spacing_);
            if (j) max_dy = std::max(max_dy, std::abs(m - margins_[margins_.size()-nx_]) / spacing_);
            heights_.push_back(h);
            margins_.push_back(m);
        }
    }
    if (input >> magic || *std::max_element(margins_.begin(), margins_.end()) <= 0)
        throw std::runtime_error("Invalid support grid domain: " + path);
    // Inside, each partial derivative is a convex combination of edge differences.
    // Outside, projection onto the box and the distance penalty are 1-Lipschitz.
    margin_lipschitz_ = std::hypot(max_dx, max_dy) + 1;
}

void SupportGrid::getBounds(double& xmin, double& xmax, double& ymin, double& ymax) const {
    xmin = x0_; xmax = x0_ + (nx_-1)*spacing_;
    ymin = y0_; ymax = y0_ + (ny_-1)*spacing_;
}

SupportGrid::Sample SupportGrid::interpolate(const std::vector<double>& grid, double x, double y) const {
    if (!std::isfinite(x) || !std::isfinite(y)) {
        const double invalid = std::numeric_limits<double>::quiet_NaN();
        return {invalid, invalid, invalid};
    }
    const double u = (x-x0_) / spacing_, v = (y-y0_) / spacing_;
    const double s = std::clamp(u, 0., double(nx_-1)), t = std::clamp(v, 0., double(ny_-1));
    const int i = std::min(static_cast<int>(s), nx_-2), j = std::min(static_cast<int>(t), ny_-2);
    const double a = s-i, b = t-j;
    const size_t k = static_cast<size_t>(j)*nx_+i;
    const double p = grid[k], q = grid[k+1], r = grid[k+nx_], w = grid[k+nx_+1];
    return {(1-b)*((1-a)*p+a*q) + b*((1-a)*r+a*w),
            u == s ? ((1-b)*(q-p)+b*(w-r))/spacing_ : 0.,
            v == t ? ((1-a)*(r-p)+a*(w-q))/spacing_ : 0.};
}

double SupportGrid::height(double x, double y) const { return interpolate(heights_, x, y).value; }

void SupportGrid::gradient(double x, double y, double& hx, double& hy) const {
    const auto h = interpolate(heights_, x, y);
    hx = h.dx; hy = h.dy;
}

double SupportGrid::margin(double x, double y, double& dx, double& dy) const {
    const auto m = interpolate(margins_, x, y);
    double xmin, xmax, ymin, ymax;
    getBounds(xmin, xmax, ymin, ymax);
    const double ox = x-std::clamp(x, xmin, xmax), oy = y-std::clamp(y, ymin, ymax);
    const double length = std::hypot(ox, oy);
    dx = m.dx - (length > 0 ? ox/length : 0.);
    dy = m.dy - (length > 0 ? oy/length : 0.);
    return m.value - length;
}
