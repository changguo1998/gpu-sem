#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <utility>
#include <vector>

void gll_quadrature(int order, std::vector<double>& points, std::vector<double>& weights);

namespace sem::sampling {
using Point = std::array<double, 3>;
using Weights = std::array<double, 8>;
using Evaluate = void (*)(std::size_t, const double*, const double*, const double*, double*);
constexpr double relative_tolerance = 1e-9;
constexpr int levels = 10;

struct Stencil {
    std::size_t node;
    std::vector<Weights> axial;
    std::array<Weights, levels> interior;
};

inline Weights weights_at(Point point, const Point& direction, double step) {
    for (int i = 0; i < 3; ++i)
        point[i] += step * direction[i];
    Weights weights{};
    for (int corner = 0; corner < 8; ++corner) {
        weights[corner] = 0.125;
        for (int i = 0; i < 3; ++i)
            weights[corner] *= 1 + ((corner & (4 >> i)) ? point[i] : -point[i]);
    }
    return weights;
}

inline std::vector<Stencil> stencils(const std::vector<double>& nodes) {
    double step = 1e-3;
    for (std::size_t i = 1; i < nodes.size(); ++i)
        step = std::min(step, (nodes[i] - nodes[i - 1]) / 2);
    std::vector<Stencil> result;
    std::size_t index = 0;
    for (double xi : nodes)
        for (double eta : nodes)
            for (double zeta : nodes) {
                Point point{xi, eta, zeta}, inward{};
                for (int i = 0; i < 3; ++i)
                    if (std::abs(point[i]) == 1)
                        inward[i] = -point[i];
                const auto node = index++;
                if (inward == Point{})
                    continue;
                Stencil stencil{node, {}, {}};
                for (int i = 0; i < 3; ++i)
                    for (double sign : {-1., 1.}) {
                        if (sign * inward[i] < 0)
                            continue;
                        Point axis{};
                        axis[i] = sign;
                        for (int k = 0; k < 3; ++k)
                            stencil.axial.push_back(weights_at(point, axis, step / (1 << k)));
                    }
                for (int k = 0; k < levels; ++k)
                    stencil.interior[k] = weights_at(point, inward, step / (1 << k));
                result.push_back(std::move(stencil));
            }
    return result;
}

enum class State { smooth, jump, pending };

inline State classify(double origin, double coarse, double middle, double fine, double tolerance) {
    const double limit = 2 * fine - middle;
    if (!(std::abs(2 * middle - coarse - limit) <= tolerance))
        return State::pending;
    if (std::abs(limit - origin) <= 4 * tolerance)
        return State::smooth;
    return std::abs(fine - middle) <= 0.25 * std::abs(fine - origin) ? State::jump
                                                                     : State::pending;
}

using Corners = std::array<const double*, 8>;

inline Point map_point(const Corners& corners, const Weights& weights) {
    Point point{};
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 3; ++j)
            point[j] += weights[i] * corners[i][j];
    return point;
}

inline State refine(const Stencil& stencil, const Corners& corners, Evaluate evaluate,
                    const double* samples, double& origin) {
    const double scale = std::max(1., std::abs(origin));
    bool flagged = false;
    for (std::size_t i = 0; i < stencil.axial.size(); i += 3)
        flagged |= classify(origin, samples[i], samples[i + 1], samples[i + 2],
                            relative_tolerance * scale) != State::smooth;
    samples += stencil.axial.size();
    double coarse = samples[0], middle = samples[1], fine = samples[2];
    for (int k = 2; k < levels; ++k) {
        if (k > 2) {
            const Point point = map_point(corners, stencil.interior[k]);
            evaluate(1, &point[0], &point[1], &point[2], &fine);
        }
        const auto state = classify(origin, coarse, middle, fine,
                                    relative_tolerance * std::max(scale, std::abs(fine)));
        // Confirm disagreements between the axial and strictly interior rays.
        if (state != State::pending && (k > 2 || flagged == (state == State::jump))) {
            if (state == State::jump)
                origin = 2 * fine - middle;
            return state;
        }
        coarse = middle;
        middle = fine;
    }
    return State::pending;
}

inline std::size_t correct_faces(const std::vector<double>& coordinates,
                                 const std::vector<double>& nodes,
                                 std::array<Evaluate, 3> evaluate, std::array<double*, 3> fields) {
    const auto plan = stencils(nodes);
    const auto width = nodes.size();
    const auto stride = width * width * width;
    std::size_t corrected = 0, unresolved = 0;
    std::vector<double> x, y, z, samples;
    for (std::size_t start = 0; start < coordinates.size() / 3; start += stride) {
        Corners corners{};
        for (int i = 0; i < 8; ++i) {
            const auto offset =
                ((i >> 2) * width * width + ((i >> 1) & 1) * width + (i & 1)) * (width - 1);
            corners[i] = coordinates.data() + 3 * (start + offset);
        }
        x.clear();
        y.clear();
        z.clear();
        auto append = [&](const Weights& weights) {
            const auto point = map_point(corners, weights);
            x.push_back(point[0]);
            y.push_back(point[1]);
            z.push_back(point[2]);
        };
        for (const auto& stencil : plan) {
            for (const auto& weights : stencil.axial)
                append(weights);
            for (int k = 0; k < 3; ++k)
                append(stencil.interior[k]);
        }
        samples.resize(x.size());
        for (int i = 0; i < 3; ++i) {
            if (samples.empty())
                continue;
            evaluate[i](x.size(), x.data(), y.data(), z.data(), samples.data());
            std::size_t offset = 0;
            for (const auto& stencil : plan) {
                auto state = refine(stencil, corners, evaluate[i], samples.data() + offset,
                                    fields[i][start + stencil.node]);
                corrected += state == State::jump;
                unresolved += state == State::pending;
                offset += stencil.axial.size() + 3;
            }
        }
    }
    std::fprintf(stderr, "Material samples: corrected=%zu unresolved=%zu\n", corrected,
                 unresolved);
    if (unresolved)
        std::fprintf(stderr,
                     "Warning: retained original values for unresolved material samples\n");
    return corrected;
}
}  // namespace sem::sampling
