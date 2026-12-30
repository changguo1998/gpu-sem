// Variable-coefficient SLS verification on affine cubes, SI units.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "sem/assembly.hpp"
#include "sem/attenuation.hpp"
#include "sem/element.hpp"
#include "sem/gll.hpp"

namespace {
using Vector = std::vector<double>;
using Triple = std::array<double, 3>;
using Tensor = std::array<double, 6>;
constexpr Triple amplitude{.001, -.002, .003};
constexpr Triple relaxation{3.183098861837907, .4109362960409999, .05305164769729845};
// Normalized weights for Q_mu=25 and Q_kappa=35 at 1 Hz.
constexpr Triple shear_weights{.055513272618200056, .044785852276839275, .06291953504853409};
constexpr Triple bulk_weights{.04140760588960411, .032837924389892366, .04528376836741742};
constexpr double frequency = 2 * M_PI;
constexpr double reference_shear_modulus = 2500. * 2300 * 2300;
constexpr double base_bulk = 2500. * 4000 * 4000 - 4 * reference_shear_modulus / 3;

struct TimeFactors {
    double value, velocity, acceleration;
    Triple memory;
    explicit TimeFactors(double time) {
        double cosine = std::cos(frequency * time), sine = std::sin(frequency * time);
        value = (1 - cosine) / 2;
        velocity = frequency * sine / 2;
        acceleration = frequency * frequency * cosine / 2;
        for (int i = 0; i < 3; i++) {
            double ratio = frequency * relaxation[i];
            double transient = std::exp(-time / relaxation[i]);
            memory[i] =
                .5 * (1 - transient - (cosine + ratio * sine - transient) / (1 + ratio * ratio));
        }
    }
};

struct Node {
    double density, shear_modulus, bulk, volume;
    Triple shape, shear, compression;
    std::array<Triple, 4> divergence{};
    std::array<Tensor, 4> stress{};

    void initialize(Triple position, bool polynomial, int loss) {
        Triple value, first, second;
        for (int i = 0; i < 3; i++) {
            double coordinate = position[i];
            double product = coordinate * (1 - coordinate);
            value[i] = polynomial ? product * product : std::pow(std::sin(M_PI * coordinate), 2);
            first[i] = (polynomial ? 2 * product * (1 - 2 * coordinate)
                                   : M_PI * std::sin(frequency * coordinate)) /
                       1000;
            second[i] = (polynomial ? 2 - 12 * product
                                    : 2 * M_PI * M_PI * std::cos(frequency * coordinate)) /
                        1e6;
        }
        // Analytical spatial derivatives of the scalar displacement profile.
        Triple gradient{}, trace_gradient{};
        double trace = 0, laplacian = 0;
        for (int i = 0; i < 3; i++) {
            shape[i] = amplitude[i] * value[0] * value[1] * value[2];
            gradient[i] = first[i] * value[(i + 1) % 3] * value[(i + 2) % 3];
            trace += amplitude[i] * gradient[i];
            for (int j = 0; j < 3; j++) {
                double hessian = i == j ? second[i] * value[(i + 1) % 3] * value[(i + 2) % 3]
                                        : first[i] * first[j] * value[3 - i - j];
                if (i == j)
                    laplacian += hessian;
                trace_gradient[i] += amplitude[j] * hessian;
            }
        }
        // Each branch has separate derivatives of shear and bulk stiffness.
        density = 2500 * (1 + .1 * position[2]);
        shear_modulus = reference_shear_modulus * (1 + .15 * position[0]);
        bulk = base_bulk * (1 + .2 * position[1]);
        double slope = loss == 2 ? .2 : 0;
        for (int branch = 0; branch < 4; branch++) {
            double shear_base = branch ? (loss ? shear_weights[branch - 1] : 0) : 1;
            double bulk_base = branch ? (loss ? bulk_weights[branch - 1] : 0) : 1;
            double shear_scale = branch ? shear_base * (1 + slope * position[2]) : 1;
            double bulk_scale = branch ? bulk_base * (1 - slope * position[2]) : 1;
            if (branch) {
                shear[branch - 1] = shear_scale;
                compression[branch - 1] = bulk_scale;
            }
            Triple shear_gradient{.00015 * reference_shear_modulus * shear_scale, 0,
                                  branch ? shear_modulus * shear_base * slope / 1000 : 0};
            Triple bulk_gradient{0, .0002 * base_bulk * bulk_scale,
                                 branch ? -bulk * bulk_base * slope / 1000 : 0};
            for (int i = 0; i < 3; i++) {
                divergence[branch][i] = shear_modulus * shear_scale *
                                            (amplitude[i] * laplacian + trace_gradient[i] / 3) +
                                        bulk * bulk_scale * trace_gradient[i] +
                                        bulk_gradient[i] * trace;
                for (int j = 0; j < 3; j++) {
                    double deviator = amplitude[i] * gradient[j] + amplitude[j] * gradient[i] -
                                      (i == j ? 2 * trace / 3 : 0);
                    divergence[branch][i] += shear_gradient[j] * deviator;
                    stress[branch][SLS::voigt_index(i, j)] =
                        shear_modulus * shear_scale * deviator +
                        (i == j ? bulk * bulk_scale * trace : 0);
                }
            }
        }
    }
};

struct Mesh {
    int cells, points, local_count, global_count;
    Vector weights, derivative, jacobian, dxi_dx, lambda, shear_modulus, mass;
    std::vector<int32_t> mapping;
    std::vector<Node> nodes;
    Mesh(int count, int order, bool polynomial, int loss) {
        auto locations = sem::gll_nodes(order);
        weights = sem::gll_weights(order, locations);
        derivative = sem::gll_derivative_matrix(order, locations);
        cells = count * count * count;
        points = order + 1;
        local_count = cells * points * points * points;
        int width = count * order + 1;
        global_count = width * width * width;
        double half = 500. / count;
        jacobian.assign(local_count, half * half * half);
        dxi_dx.resize(9 * local_count);
        nodes.resize(local_count);
        mass.resize(global_count);
        for (int index = 0; index < local_count; index++) {
            int local = index, cell = index / (points * points * points), global = 0;
            Triple position{};
            auto& node = nodes[index];
            node.volume = jacobian[index];
            for (int axis = 2; axis >= 0; axis--) {
                int offset = local % points, element = cell % count;
                position[axis] = (element + .5 * (locations[offset] + 1)) / count;
                global = global * width + element * order + offset;
                dxi_dx[9 * index + 4 * axis] = 1 / half;
                node.volume *= weights[offset];
                cell /= count;
                local /= points;
            }
            node.initialize(position, polynomial, loss);
            mass[global] += node.density * node.volume;
            mapping.push_back(global);
            shear_modulus.push_back(node.shear_modulus);
            lambda.push_back(node.bulk - 2 * node.shear_modulus / 3);
        }
    }
};

double squared(double value) {
    return value * value;
}
double norm(const Vector& values) {
    return std::sqrt(std::inner_product(values.begin(), values.end(), values.begin(), 0.));
}

struct State {
    const Mesh& mesh;
    double solver_dt;
    Vector displacement, velocity, acceleration, internal, local_displacement, local_force, memory,
        strain, decay, shear, bulk;
    State(const Mesh& grid, double interval) : mesh(grid), solver_dt(interval) {
        int count = mesh.local_count;
        displacement.resize(3 * mesh.global_count);
        velocity = acceleration = internal = displacement;
        local_displacement.resize(3 * count);
        local_force = local_displacement;
        memory.resize(18 * count);
        strain.resize(6 * count);
        decay.resize(3 * count);
        shear.resize(6 * count);
        bulk = shear;
        Vector stress_time(3 * count), shear_time(stress_time), bulk_time(stress_time);
        for (int index = 0; index < count; index++) {
            const auto& node = mesh.nodes[index];
            auto ratio = [](Triple weights) {
                return 3 / (1 - weights[0] - weights[1] - weights[2]);
            };
            for (int i = 0; i < 3; i++) {
                stress_time[3 * index + i] = relaxation[i];
                shear_time[3 * index + i] =
                    relaxation[i] * (1 + node.shear[i] * ratio(node.shear));
                bulk_time[3 * index + i] =
                    relaxation[i] * (1 + node.compression[i] * ratio(node.compression));
                acceleration[3 * mesh.mapping[index] + i] =
                    node.shape[i] * TimeFactors(0).acceleration;
            }
        }
        SLS::precompute_sls_coefficients(stress_time.data(), shear_time.data(), bulk_time.data(),
                                         count, solver_dt, decay.data(), shear.data(),
                                         bulk.data());
    }

    void assemble() {
        int width = mesh.points;
        sem::gather_from_rank(displacement, mesh.mapping, mesh.cells, width * width * width,
                              local_displacement);
        std::fill(local_force.begin(), local_force.end(), 0);
        sem::compute_element_residual(
            mesh.cells, mesh.dxi_dx.data(), mesh.jacobian.data(), mesh.lambda.data(),
            mesh.shear_modulus.data(), mesh.derivative.data(), mesh.weights.data(), width,
            local_displacement.data(), local_force.data(), nullptr, nullptr, nullptr,
            memory.data(), strain.data(), decay.data(), shear.data(), bulk.data(), true);
        std::fill(internal.begin(), internal.end(), 0);
        sem::scatter_to_rank(local_force, mesh.mapping, mesh.cells, width * width * width,
                             internal);
    }

    void advance(const TimeFactors& time) {
        for (size_t index = 0; index < velocity.size(); index++) {
            velocity[index] += .5 * solver_dt * acceleration[index];
            displacement[index] += solver_dt * velocity[index];
        }
        assemble();
        for (int index = 0; index < mesh.local_count; index++) {
            const auto& node = mesh.nodes[index];
            for (int i = 0; i < 3; i++) {
                double body = node.density * node.shape[i] * time.acceleration -
                              node.divergence[0][i] * time.value;
                for (int j = 0; j < 3; j++)
                    body += node.divergence[j + 1][i] * time.memory[j];
                internal[3 * mesh.mapping[index] + i] += body * node.volume;
            }
        }
        for (size_t index = 0; index < velocity.size(); index++) {
            acceleration[index] = internal[index] / mesh.mass[index / 3];
            velocity[index] += .5 * solver_dt * acceleration[index];
        }
    }

    double static_check() {
        TimeFactors time(.5);
        Vector inertia(displacement), body(displacement);
        std::fill(decay.begin(), decay.end(), 1);
        std::fill(shear.begin(), shear.end(), 0);
        std::fill(bulk.begin(), bulk.end(), 0);
        for (int index = 0; index < mesh.local_count; index++) {
            const auto& node = mesh.nodes[index];
            for (int i = 0; i < 3; i++) {
                int component = 3 * mesh.mapping[index] + i;
                displacement[component] = node.shape[i] * time.value;
                inertia[component] = mesh.mass[component / 3] * node.shape[i] * time.acceleration;
                double divergence = node.divergence[0][i] * time.value;
                for (int j = 0; j < 3; j++)
                    divergence -= node.divergence[j + 1][i] * time.memory[j];
                body[component] +=
                    node.volume * (node.density * node.shape[i] * time.acceleration - divergence);
            }
            for (int j = 0; j < 3; j++) {
                const auto& tensor = node.stress[j + 1];
                double pressure = (tensor[0] + tensor[1] + tensor[2]) / 3;
                for (int k = 0; k < 6; k++)
                    memory[18 * index + 6 * j + k] =
                        (k == 2 ? pressure : tensor[k] - (k < 2 ? pressure : 0)) * time.memory[j];
            }
        }
        assemble();
        double denominator = norm(body) + norm(inertia) + norm(internal);
        for (size_t i = 0; i < body.size(); i++)
            body[i] += internal[i] - inertia[i];
        return norm(body) / denominator;
    }

    std::array<Tensor, 4> stresses(int index) const {
        std::array<Tensor, 4> result{};
        const auto& node = mesh.nodes[index];
        for (int branch = 0; branch < 4; branch++) {
            auto data =
                branch ? memory.data() + 18 * index + 6 * (branch - 1) : strain.data() + 6 * index;
            double shear_scale = branch ? 1 : 2 * node.shear_modulus;
            double pressure = data[2] * (branch ? 1 : node.bulk);
            result[branch] = {data[0] * shear_scale + pressure,
                              data[1] * shear_scale + pressure,
                              -(data[0] + data[1]) * shear_scale + pressure,
                              data[3] * shear_scale,
                              data[4] * shear_scale,
                              data[5] * shear_scale};
            if (branch)
                for (int k = 0; k < 6; k++)
                    result[0][k] -= result[branch][k];
        }
        return result;
    }
};

struct Statistics {
    Tensor error{}, reference{}, difference{};
    void sample(const State& coarse, const State& fine, const TimeFactors& time) {
        Tensor local_error{}, local_reference{}, local_difference{};
        const auto& mesh = fine.mesh;
        for (int index = 0; index < mesh.local_count; index++) {
            const auto& node = mesh.nodes[index];
            auto add = [&](int field, double exact, double first, double second) {
                local_error[field] += node.volume * squared(second - exact);
                local_reference[field] += node.volume * squared(exact);
                local_difference[field] += node.volume * squared(first - second);
            };
            for (int i = 0; i < 3; i++) {
                int component = 3 * mesh.mapping[index] + i;
                add(0, node.shape[i] * time.value, coarse.displacement[component],
                    fine.displacement[component]);
                add(1, node.shape[i] * time.velocity, coarse.velocity[component],
                    fine.velocity[component]);
            }
            auto first = coarse.stresses(index), second = fine.stresses(index);
            for (int k = 0; k < 6; k++) {
                double exact = node.stress[0][k] * time.value;
                for (int j = 1; j < 4; j++) {
                    double branch = node.stress[j][k] * time.memory[j - 1];
                    exact -= branch;
                    add(2 + j, branch, first[j][k], second[j][k]);
                }
                add(2, exact, first[0][k], second[0][k]);
            }
        }
        for (int i = 0; i < 6; i++) {
            if (!std::isfinite(local_error[i] + local_difference[i]))
                throw std::runtime_error("Nonfinite numerical solution");
            error[i] = std::max(error[i], local_error[i]);
            reference[i] = std::max(reference[i], local_reference[i]);
            difference[i] = std::max(difference[i], local_difference[i]);
        }
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 6)
        return 2;
    int count = std::stoi(argv[1]), order = std::stoi(argv[2]), loss = std::stoi(argv[3]),
        steps = std::stoi(argv[4]);
    bool polynomial = std::stoi(argv[5]);
    Mesh mesh(count, order, polynomial, loss);
    if (polynomial) {
        double residual = State(mesh, 1. / steps).static_check();
        std::cout << "residual " << residual << std::endl;
        if (!(residual <= 1e-10))
            return 1;
    }
    State coarse(mesh, 1. / steps), fine(mesh, .5 / steps);
    Statistics results;
    for (int index = 1; index <= steps; index++) {
        TimeFactors time(double(index) / steps);
        coarse.advance(time);
        fine.advance(TimeFactors((index - .5) / steps));
        fine.advance(time);
        if (index % (steps / 100) == 0)
            results.sample(coarse, fine, time);
    }
    for (int i = 0; i < 6; i++) {
        if (results.reference[i] == 0 && (results.error[i] != 0 || results.difference[i] != 0))
            return 1;
        double scale = results.reference[i] ? results.reference[i] : 1;
        std::cout << i << " " << std::sqrt(results.error[i] / scale) << " "
                  << std::sqrt(results.difference[i] / scale) << std::endl;
    }
}
