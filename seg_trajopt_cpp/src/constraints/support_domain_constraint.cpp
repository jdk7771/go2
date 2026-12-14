#include "constraints/support_domain_constraint.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

SupportDomainConstraint::SupportDomainConstraint(int coeffs, int samples, SupportGrids grids,
                                                 std::shared_ptr<ChebyshevBasis> basis)
    : coeffs_(coeffs), samples_(samples), grids_(std::move(grids)), basis_(std::move(basis)),
      phi_(coeffs * samples) {
    std::vector<double> s(samples_);
    for (int i = 0; i < samples_; ++i) s[i] = double(i)/(samples_-1);
    basis_->computeBasisMatrix(s.data(), samples_, coeffs_, phi_.data());
}

void SupportDomainConstraint::eval_g(const double* x, double* g) {
    evaluate(x, g, nullptr);
}

void SupportDomainConstraint::eval_jac_g(const double* x, double* values, int) {
    evaluate(x, nullptr, values);
}

void SupportDomainConstraint::evaluate(const double* x, double* g, double* values) const {
    for (int row = 0; row < getNumConstraints(); ++row) {
        const int body = row / samples_;
        const double* phi = phi_.data() + (row % samples_) * coeffs_;
        const double* cx = x + blocks_[body]*coeffs_;
        const double px = std::inner_product(phi, phi+coeffs_, cx, 0.);
        const double py = std::inner_product(phi, phi+coeffs_, cx+coeffs_, 0.);
        double dx, dy;
        const double margin = grids_[body]->margin(px, py, dx, dy);
        if (g) g[row] = margin;
        if (!values) continue;
        for (double derivative : {dx, dy})
            for (int j = 0; j < coeffs_; ++j) *values++ = derivative * phi[j];
    }
}

int SupportDomainConstraint::getJacobianStructure(int* rows, int* cols, int offset) {
    const int count = 2 * coeffs_ * getNumConstraints();
    if (!rows || !cols) return count;
    for (int row = 0; row < getNumConstraints(); ++row)
        for (int j = 0; j < 2 * coeffs_; ++j) {
            *rows++ = offset + row;
            *cols++ = blocks_[row / samples_] * coeffs_ + j;
        }
    return count;
}

void SupportDomainConstraint::getBounds(double* lower, double* upper, int) {
    std::fill_n(lower, getNumConstraints(), 0.);
    std::fill_n(upper, getNumConstraints(), 1e20);
}

bool SupportDomainConstraint::coversTrajectory(const double* coefficients) const {
    for (size_t body = 0; body < grids_.size(); ++body) {
        const auto& grid = *grids_[body];
        const double* cx = coefficients + blocks_[body]*coeffs_;
        const double* cy = cx + coeffs_;
        // |d T_k(2s-1)/ds| <= 2 k^2 on [0,1].
        double speed_bound = 0.;
        for (int k = 1; k < coeffs_; ++k)
            speed_bound += 2.*k*k*std::hypot(cx[k], cy[k]);
        const double rate = grid.marginLipschitz()*speed_bound;
        auto covered = [&](const auto& self, double lo, double hi, int depth) -> bool {
            const double mid = (lo+hi)/2;
            const double px = basis_->evalPoint(mid, cx, coeffs_);
            const double py = basis_->evalPoint(mid, cy, coeffs_);
            double dx, dy;
            const double margin = grid.margin(px, py, dx, dy);
            if (!std::isfinite(margin) || margin <= 0.) return false;
            if (margin > rate*(hi-lo)/2) return true;
            // Unresolved intervals at maximum depth are rejected.
            return depth < 20 && self(self, lo, mid, depth+1) && self(self, mid, hi, depth+1);
        };
        if (!covered(covered, 0., 1., 0)) return false;
    }
    return true;
}
