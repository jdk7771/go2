#pragma once

// World-frame horizontal coordinates and height in metres.
class HeightField {
public:
    virtual ~HeightField() = default;
    virtual double height(double x, double y) const = 0;
    virtual void gradient(double x, double y, double& hx, double& hy) const = 0;
    virtual void getBounds(double& xmin, double& xmax, double& ymin, double& ymax) const = 0;
};
