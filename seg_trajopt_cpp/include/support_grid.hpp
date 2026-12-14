#pragma once

#include "height_field.hpp"
#include <string>
#include <vector>

// One fixed support patch. Finite height extension is for solver trial points.
// Physical contact also requires a positive domain margin (metres).
class SupportGrid final : public HeightField {
public:
    explicit SupportGrid(const std::string& path);
    double height(double x, double y) const override;
    void gradient(double x, double y, double& hx, double& hy) const override;
    void getBounds(double& xmin, double& xmax, double& ymin, double& ymax) const override;
    double margin(double x, double y, double& dx, double& dy) const;
    double marginLipschitz() const { return margin_lipschitz_; }

private:
    struct Sample { double value, dx, dy; };
    Sample interpolate(const std::vector<double>& grid, double x, double y) const;
    int nx_, ny_;
    double x0_, y0_, spacing_, margin_lipschitz_;
    std::vector<double> heights_, margins_;
};
