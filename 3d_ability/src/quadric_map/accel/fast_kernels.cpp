// CPU kernels for the piecewise quadric mapper. Arrays use row-major C layout.
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <vector>

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using VecMap = Eigen::Map<const Vector3d>;

namespace {
constexpr double eps = 1e-12;
constexpr double infinity = std::numeric_limits<double>::infinity();

class SpatialHash {
public:
    SpatialHash(const double* data, int count, double width) : point_bucket(count) {
        if (!count) return;
        Vector3d lower = VecMap(data);
        for (int i = 1; i < count; ++i) lower = lower.cwiseMin(VecMap(data + 3*i));
        std::unordered_map<std::uint64_t, int> lookup;
        std::vector<Eigen::Vector3i> cells;
        for (int i = 0; i < count; ++i) {
            Eigen::Vector3i cell = ((VecMap(data + 3*i) - lower) / width).array().floor().cast<int>();
            const auto [entry, inserted] = lookup.emplace(key(cell), static_cast<int>(cells.size()));
            if (inserted) {
                cells.push_back(cell);
                buckets.emplace_back();
            }
            point_bucket[i] = entry->second;
            buckets[entry->second].push_back(i);
        }
        nearby.resize(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) {
            for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dz = -1; dz <= 1; ++dz) {
                        const Eigen::Vector3i cell = cells[i] + Eigen::Vector3i(dx, dy, dz);
                        if (cell.minCoeff() < 0) continue;
                        const auto entry = lookup.find(key(cell));
                        if (entry != lookup.end()) nearby[i].push_back(entry->second);
                    }
        }
    }

    template<typename Function>
    void visit(int point, Function function) const {
        for (int bucket : nearby[point_bucket[point]])
            for (int j : buckets[bucket]) function(j);
    }

private:
    static std::uint64_t key(const Eigen::Vector3i& p) {
        return (static_cast<std::uint64_t>(p[0]) << 42) |
               (static_cast<std::uint64_t>(p[1]) << 21) | static_cast<std::uint64_t>(p[2]);
    }
    std::vector<int> point_bucket;
    std::vector<std::vector<int>> buckets, nearby;
};

double percentile95(std::vector<double>& values) {
    const double position = 0.95*(values.size()-1);
    const auto index = static_cast<std::size_t>(position);
    std::nth_element(values.begin(), values.begin()+index, values.end());
    if (index+1 == values.size()) return values[index];
    return values[index] + (position-index)*
        (*std::min_element(values.begin()+index+1, values.end())-values[index]);
}

struct Errors {
    double rmse, mae, p95, max;
};

Errors residual_stats(const std::vector<Vector6d>& design, const std::vector<double>& target,
                      const Vector6d& coefficients) {
    std::vector<double> errors(target.size());
    double squared = 0, sum = 0, largest = 0;
    for (std::size_t i = 0; i < target.size(); ++i) {
        const double residual = std::abs(target[i]-design[i].dot(coefficients));
        errors[i] = residual;
        squared += residual*residual;
        sum += residual;
        largest = std::max(largest, residual);
    }
    return {std::sqrt(squared/target.size()), sum/target.size(), percentile95(errors), largest};
}

void fit_one(const double* points, const int* ids, int size, double ridge, double plane_rmse,
             double plane_p95, double improvement, double* result) {
    Vector3d mean = Vector3d::Zero();
    for (int i = 0; i < size; ++i) mean += VecMap(points + 3*ids[i]);
    mean /= size;
    Matrix3d scatter = Matrix3d::Zero();
    for (int i = 0; i < size; ++i) {
        const Vector3d offset = VecMap(points + 3*ids[i]) - mean;
        scatter.noalias() += offset * offset.transpose();
    }
    // Iterative symmetric solver here also handles nearly line-shaped fits.
    Vector3d normal = Eigen::SelfAdjointEigenSolver<Matrix3d>(scatter).eigenvectors().col(0);
    int sign_axis = std::abs(normal.z()) > 1e-8 ? 2 : (std::abs(normal.x()) >= std::abs(normal.y()) ? 0 : 1);
    if (normal[sign_axis] < 0) normal = -normal;
    const Vector3d axis = std::abs(normal.x()) < 0.85 ? Vector3d::UnitX() : Vector3d::UnitY();
    const Vector3d u = (axis - axis.dot(normal)*normal).normalized();
    Matrix3d frame;
    frame.col(0) = u;
    frame.col(1) = normal.cross(u);
    frame.col(2) = normal;
    Matrix6d gram = Matrix6d::Zero();
    Vector6d rhs = Vector6d::Zero();
    std::vector<Vector6d> design(size);
    std::vector<double> target(size);
    for (int i = 0; i < size; ++i) {
        const Vector3d local = frame.transpose()*(VecMap(points+3*ids[i])-mean);
        const double x = local.x(), y = local.y();
        auto& phi = design[i];
        phi << 1, x, y, x*x, x*y, y*y;
        target[i] = local.z();
        gram.noalias() += phi*phi.transpose();
        rhs.noalias() += phi*local.z();
    }
    gram.diagonal().head<3>().array() += 1e-12;
    gram.diagonal().tail<3>().array() += ridge;
    const Matrix3d plane_gram = gram.topLeftCorner<3, 3>();
    const auto plane_factor = plane_gram.ldlt();
    Vector6d coefficients = Vector6d::Zero();
    coefficients.head<3>() = plane_factor.solve(rhs.head<3>());
    Errors errors = residual_stats(design, target, coefficients);
    Matrix6d covariance = Matrix6d::Zero();
    bool quadric = false;
    if (errors.rmse > plane_rmse || errors.p95 > plane_p95) {
        const auto factor = gram.ldlt();
        const Vector6d curved = factor.solve(rhs);
        const Errors curved_errors = residual_stats(design, target, curved);
        if (errors.rmse - curved_errors.rmse >= improvement) {
            quadric = true;
            errors = curved_errors;
            coefficients = curved;
            covariance = factor.solve(Matrix6d::Identity());
        }
    }
    if (!quadric) covariance.topLeftCorner<3, 3>() = plane_factor.solve(Matrix3d::Identity());
    covariance *= errors.rmse*errors.rmse*size/std::max(size-(quadric ? 6 : 3), 1);
    std::copy(mean.data(), mean.data()+3, result);
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col) result[3+3*row+col] = frame(row, col);
    std::copy(coefficients.data(), coefficients.data()+6, result+12);
    result[18] = errors.rmse;
    result[19] = errors.mae;
    result[20] = errors.p95;
    result[21] = errors.max;
    result[22] = quadric;
    for (int row = 0; row < 6; ++row)
        for (int col = 0; col < 6; ++col) result[23+6*row+col] = covariance(row, col);
}

// Lower envelope of parabolas (squared grid distance), evaluated line by line.
void transform_axis(std::vector<double>& values, int length, int stride, int threads) {
    const int lines = static_cast<int>(values.size())/length;
    #pragma omp parallel if(threads > 1 && values.size() >= 32000) num_threads(threads)
    {
        std::vector<int> sites(length);
        std::vector<double> switches(length+1), line(length);
        #pragma omp for schedule(static)
        for (int i = 0; i < lines; ++i) {
            const int begin = (i/stride)*stride*length + i%stride;
            int nonzero = 0;
            while (nonzero < length && values[begin+nonzero*stride] == 0) ++nonzero;
            if (nonzero == length) continue;
            int top = -1;
            for (int q = 0; q < length; ++q) {
                const double fq = values[begin+q*stride];
                line[q] = fq;
                if (!std::isfinite(fq)) continue;
                double split = -infinity;
                while (top >= 0) {
                    const int r = sites[top];
                    split = (fq-line[r]+static_cast<double>(q-r)*(q+r))/(2.0*(q-r));
                    if (split > switches[top]) break;
                    --top;
                }
                sites[++top] = q;
                switches[top] = top == 0 ? -infinity : split;
                switches[top+1] = infinity;
            }
            if (top < 0) continue;
            int active = 0;
            for (int q = 0; q < length; ++q) {
                while (switches[active+1] < q) ++active;
                const double delta = q-sites[active];
                values[begin+q*stride] = delta*delta + line[sites[active]];
            }
        }
    }
}
}  // namespace

extern "C" {

void qm_raycast_logodds(const double* starts, const double* ends, const int* hits,
                        int count, int nx, int ny, int nz, int threads, int* free_counts) {
    const int shape[3] = {nx, ny, nz};
    const double inf = std::numeric_limits<double>::infinity();
    #pragma omp parallel for num_threads(threads) schedule(static) if(count >= 256)
    for (int ray = 0; ray < count; ++ray) {
        const double* start = starts + 3*ray;
        const double* end = ends + 3*ray;
        const int* hit = hits + 3*ray;
        double delta[3], crossing[3], increment[3], entry = 0., exit = 1.;
        int cell[3], step[3];
        bool intersects = true;
        for (int axis = 0; axis < 3; ++axis) {
            delta[axis] = end[axis] - start[axis];
            if (delta[axis] != 0.) {
                const double first = -start[axis]/delta[axis];
                const double last = (shape[axis] - start[axis])/delta[axis];
                entry = std::max(entry, std::min(first, last));
                exit = std::min(exit, std::max(first, last));
            } else if (start[axis] < 0. || start[axis] >= shape[axis]) intersects = false;
        }
        if (!intersects || entry >= exit) continue;
        for (int axis = 0; axis < 3; ++axis) {
            step[axis] = (delta[axis] > 0.) - (delta[axis] < 0.);
            const double at_entry = start[axis] + entry*delta[axis] + 1e-9*step[axis];
            cell[axis] = step[axis] == 0 ? hit[axis] :
                static_cast<int>(std::floor(std::clamp(at_entry, 0., double(shape[axis] - 1))));
            crossing[axis] = step[axis] == 0 ? inf :
                (cell[axis] + (step[axis] > 0) - start[axis])/delta[axis];
            increment[axis] = step[axis] == 0 ? inf : std::abs(1./delta[axis]);
        }
        while (cell[0] >= 0 && cell[0] < nx && cell[1] >= 0 && cell[1] < ny &&
               cell[2] >= 0 && cell[2] < nz) {
            if (cell[0] == hit[0] && cell[1] == hit[1] && cell[2] == hit[2]) break;
            const int index = (cell[0]*ny + cell[1])*nz + cell[2];
            #pragma omp atomic update
            ++free_counts[index];
            const double next = std::min({crossing[0], crossing[1], crossing[2]});
            if (next >= exit - 1e-10) break;
            for (int axis = 0; axis < 3; ++axis) {
                if (crossing[axis] <= next + 1e-10) {
                    cell[axis] += step[axis];
                    crossing[axis] += increment[axis];
                }
            }
        }
    }
}
void qm_normals(const double* points, int size, double radius, int k, int threads,
                double* normals, double* variation) {
    const SpatialHash hash(points, size, radius+eps);
    const double max_dist = (radius+eps)*(radius+eps);
    #pragma omp parallel if(threads > 1 && size >= 500) num_threads(threads)
    {
        std::vector<std::pair<double, int>> neighbors;
        neighbors.reserve(200);
        #pragma omp for schedule(static)
        for (int i = 0; i < size; ++i) {
            const VecMap point(points+3*i);
            neighbors.clear();
            hash.visit(i, [&](int j) {
                const double d2 = (VecMap(points+3*j)-point).squaredNorm();
                if (d2 <= max_dist)
                    neighbors.emplace_back(std::nearbyint(d2*1e12), j);
            });
            Eigen::Map<Vector3d> normal(normals+3*i);
            normal = Vector3d::UnitZ();
            variation[i] = infinity;
            const int count = std::min(k, static_cast<int>(neighbors.size()));
            if (count < 6) continue;
            if (static_cast<int>(neighbors.size()) > k)
                std::nth_element(neighbors.begin(), neighbors.begin()+k, neighbors.end());
            Vector3d mean = Vector3d::Zero();
            Matrix3d scatter = Matrix3d::Zero();
            for (int j = 0; j < count; ++j) {
                const Vector3d offset = VecMap(points+3*neighbors[j].second)-point;
                mean += offset;
                scatter.noalias() += offset*offset.transpose();
            }
            scatter.noalias() -= mean*mean.transpose()/count;
            Eigen::SelfAdjointEigenSolver<Matrix3d> solver;
            solver.computeDirect(scatter);
            const auto eigenvalues = solver.eigenvalues();
            if (eigenvalues[1] < 3e-10) continue;
            normal = solver.eigenvectors().col(0);
            variation[i] = std::max(eigenvalues[0], 0.0)/std::max(eigenvalues.sum(), 1e-20);
        }
    }
}

void qm_regions(const double* points, const double* normals, const double* variation, int size,
                double radius, double cos_angle, double plane, double seed_max, double grow_max,
                int* labels) {
    const SpatialHash hash(points, size, radius+eps);
    const double max_dist = (radius+eps)*(radius+eps);
    std::fill(labels, labels+size, -1);
    std::vector<int> seeds;
    for (int i = 0; i < size; ++i)
        if (variation[i] <= seed_max+eps) seeds.push_back(i);
    std::sort(seeds.begin(), seeds.end(), [&](int a, int b) {
        const double s = std::nearbyint(variation[a]*1e12), t = std::nearbyint(variation[b]*1e12);
        return s == t ? a < b : s < t;
    });
    std::vector<int> fifo;
    int next_label = 0;
    for (int seed : seeds) {
        if (labels[seed] >= 0) continue;
        labels[seed] = next_label;
        fifo.assign(1, seed);
        for (std::size_t index = 0; index < fifo.size(); ++index) {
            const int i = fifo[index];
            const VecMap point(points+3*i), n(normals+3*i);
            hash.visit(i, [&](int j) {
                if (labels[j] >= 0 || !std::isfinite(variation[j])) return;
                const Vector3d offset = VecMap(points+3*j)-point;
                const VecMap neighbor_n(normals+3*j);
                if (offset.squaredNorm() <= max_dist && std::abs(n.dot(neighbor_n)) >= cos_angle-eps &&
                    std::abs(n.dot(offset)) <= plane+eps && std::abs(neighbor_n.dot(offset)) <= plane+eps) {
                    labels[j] = next_label;
                    if (variation[j] <= grow_max+eps) fifo.push_back(j);
                }
            });
        }
        ++next_label;
    }
}

void qm_absorb(const double* points, int size, const int* owners, const double* quadrics,
               double radius, double max_residual, int threads, int* assignments) {
    const SpatialHash hash(points, size, radius+eps);
    const double max_dist = (radius+eps)*(radius+eps);
    #pragma omp parallel if(threads > 1 && size >= 500) num_threads(threads)
    {
        std::vector<int> candidates;
        #pragma omp for schedule(static)
        for (int i = 0; i < size; ++i) {
            assignments[i] = -1;
            if (owners[i] >= 0) continue;
            const VecMap point(points+3*i);
            candidates.clear();
            hash.visit(i, [&](int j) {
                if (owners[j] >= 0 && (VecMap(points+3*j)-point).squaredNorm() <= max_dist &&
                    std::find(candidates.begin(), candidates.end(), owners[j]) == candidates.end())
                    candidates.push_back(owners[j]);
            });
            double best = infinity;
            for (int id : candidates) {
                const double* q = quadrics+13*id;
                const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> A(q);
                const VecMap b(q+9);
                const Vector3d Ap = A*point;
                const double residual = std::abs(point.dot(Ap+2*b)+q[12])/(2*(Ap+b).norm());
                if (residual > max_residual+eps) continue;
                const double score = std::nearbyint(residual*1e12);
                if (score < best || (score == best && id < assignments[i])) {
                    best = score;
                    assignments[i] = id;
                }
            }
        }
    }
}

void qm_fit(const double* points, const int* indices, const int* offsets, int count,
            double ridge, double plane_rmse, double plane_p95, double improvement,
            int threads, double* result) {
    #pragma omp parallel for if(threads > 1 && count > 2) num_threads(threads) schedule(dynamic, 1)
    for (int i = 0; i < count; ++i)
        fit_one(points, indices+offsets[i], offsets[i+1]-offsets[i],
                ridge, plane_rmse, plane_p95, improvement, result+59*i);
}

void qm_edt(const std::uint8_t* occupied, int nx, int ny, int nz, int threads, double* out) {
    const int size = nx*ny*nz;
    std::vector<double> data(size);
    bool any_zero = false;
    for (int i = 0; i < size; ++i) {
        data[i] = occupied[i] ? infinity : 0;
        any_zero |= !occupied[i];
    }
    if (!any_zero) {
        // Match SciPy's virtual background site at index (-1, 0[, 0]).
        for (int i = 0; i < size; ++i) {
            const double x = i/(ny*nz)+1., y = (i/nz)%ny, z = i%nz;
            out[i] = std::sqrt(x*x+y*y+z*z);
        }
        return;
    }
    if (nz > 1) {
        // The innermost axis starts from a binary mask. Its nearest site is found
        // with two contiguous scans before the remaining parabola transforms.
        #pragma omp parallel for if(threads > 1 && size >= 32000) num_threads(threads) schedule(static)
        for (int line = 0; line < nx*ny; ++line) {
            const int begin = line*nz;
            int previous = -1;
            for (int z = 0; z < nz; ++z) {
                if (!occupied[begin+z]) previous = z;
                if (previous >= 0) {
                    const double separation = z-previous;
                    data[begin+z] = separation*separation;
                }
            }
            previous = nz;
            for (int z = nz-1; z >= 0; --z) {
                if (!occupied[begin+z]) previous = z;
                if (previous < nz) {
                    const double separation = previous-z;
                    data[begin+z] = std::min(data[begin+z], separation*separation);
                }
            }
        }
    }
    if (ny > 1) transform_axis(data, ny, nz, threads);
    if (nx > 1) transform_axis(data, nx, ny*nz, threads);
    #pragma omp parallel for if(threads > 1 && size >= 32000) num_threads(threads) schedule(static)
    for (int i = 0; i < size; ++i) out[i] = std::sqrt(data[i]);
}

void qm_domains_batch(std::uint8_t* masks, const int* offsets, const int* shapes,
                      int count, double spacing, int close, int threads, double* signed_distances) {
    #pragma omp parallel for if(threads > 1 && count > 1) num_threads(threads) schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) {
        const int nx = shapes[2*k], ny = shapes[2*k+1], size = nx*ny;
        std::uint8_t* mask = masks + offsets[k];
        if (close) {
            std::vector<std::uint8_t> dilated(size, 0), filled(mask, mask + size);
            for (int i = 1; i < nx-1; ++i) {
                for (int j = 1; j < ny-1; ++j) {
                    const int p = i*ny + j;
                    dilated[p] = mask[p] || mask[p-ny] || mask[p+ny] || mask[p-1] || mask[p+1];
                }
            }
            for (int i = 1; i < nx-1; ++i) {
                for (int j = 1; j < ny-1; ++j) {
                    const int p = i*ny + j;
                    const bool bracket = (mask[p-ny] && mask[p+ny]) || (mask[p-1] && mask[p+1]);
                    if (bracket && dilated[p] && dilated[p-ny] && dilated[p+ny] &&
                        dilated[p-1] && dilated[p+1]) filled[p] = 1;
                }
            }
            std::copy(filled.begin(), filled.end(), mask);
        }
        double* out = signed_distances + offsets[k];
        std::vector<std::uint8_t> inverse(size);
        std::transform(mask, mask + size, inverse.begin(), [](std::uint8_t x) { return !x; });
        std::vector<double> outside(size);
        qm_edt(mask, nx, ny, 1, 1, out);
        qm_edt(inverse.data(), nx, ny, 1, 1, outside.data());
        for (int i = 0; i < size; ++i)
            out[i] = (mask[i] ? out[i] - .5 : .5 - outside[i])*spacing;
    }
}
}  // extern "C"
