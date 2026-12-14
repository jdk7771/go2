#pragma once

#include "chebyshev_basis.hpp"
#include "constraint_base.hpp"
#include "support_grid.hpp"
#include <array>
#include <memory>
#include <vector>

using SupportGrids = std::array<std::shared_ptr<SupportGrid>, 3>; // base reference, left, right

class SupportDomainConstraint final : public ConstraintBase {
public:
    SupportDomainConstraint(int coeffs, int samples, SupportGrids grids, std::shared_ptr<ChebyshevBasis> basis);
    int getNumConstraints() const override { return 3 * samples_; }
    void eval_g(const double* x, double* g) override;
    void eval_jac_g(const double* x, double* values, int offset) override;
    void getBounds(double* lower, double* upper, int offset) override;
    int getJacobianStructure(int* rows, int* cols, int offset) override;
    bool coversTrajectory(const double* coefficients) const;

private:
    void evaluate(const double* x, double* g, double* values) const;
    int coeffs_, samples_;
    SupportGrids grids_;
    std::shared_ptr<ChebyshevBasis> basis_;
    std::vector<double> phi_;
    // Horizontal coefficient blocks for the base reference and each contact.
    static constexpr std::array<int, 3> blocks_{0, 4, 6};
};
