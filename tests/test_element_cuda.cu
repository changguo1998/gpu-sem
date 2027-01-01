/**
 * @file test_element_cuda.cu
 * @brief CUDA element residual tests — compare CUDA result against CPU reference.
 *
 * Builds only when SEM_WITH_CUDA is enabled.
 * Each test generates random input, runs the CUDA backend and compares against
 * an inline CPU reference implementation.
 */

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

#include "sem/cuda_step.hpp"
#include "sem/element.hpp"
#include "sem/gll.hpp"
#include "sem/kernel_helpers.hpp"
#include "sem/pml.hpp"
#include "sem/types.hpp"

using namespace sem;
using Catch::Matchers::WithinAbs;

namespace {

// Atomic accumulation and FMA can differ by a few rounding units.
// Scale FP32 absolute errors by the peak to handle near-zero components.
void check_residual(const std::vector<sem::Real>& cpu, const std::vector<sem::Real>& gpu) {
    REQUIRE(cpu.size() == gpu.size());
    double peak = 0;
    for (auto value : cpu)
        peak = std::max<double>(peak, std::abs(value));
    REQUIRE(peak > 0);
    for (size_t i = 0; i < cpu.size(); ++i) {
        const double tolerance = sem::single_precision
                                     ? 32 * std::numeric_limits<float>::epsilon() * peak
                                     : 1e-12 * std::max<double>(std::abs(cpu[i]), 1e-14);
        REQUIRE_THAT(gpu[i], WithinAbs(cpu[i], tolerance));
    }
}

/// Fill a vector with random uniform values in [-1, 1].
void random_fill(std::vector<sem::Real>& v, unsigned seed = 42) {
    std::srand(seed);
    for (auto& x : v) {
        x = 2.0 * static_cast<double>(std::rand()) / RAND_MAX - 1.0;
    }
}

/// Inline CPU reference for element residual (elastic, no SLS/PML).
///
/// Duplicates the elastic CPU kernel algorithm so that CUDA-only builds
/// (where sem_elastic_cuda_nompi provides only the CUDA implementation of
/// compute_element_residual) can still cross-validate the result.
void reference_element_residual(int n_elem, const sem::Real* dxi_dx, const sem::Real* jacobian,
                                const sem::Real* lambda_, const sem::Real* mu_,
                                const sem::Real* derivative_matrix, const sem::Real* weights,
                                int NGLL, const sem::Real* displacement, sem::Real* residual) {
    const int n_node = NGLL * NGLL * NGLL;
    for (int elem = 0; elem < n_elem; ++elem) {
        const sem::Real* elem_dxi_dx = dxi_dx + elem * n_node * 9;
        const sem::Real* elem_lambda = lambda_ + elem * n_node;
        const sem::Real* elem_mu = mu_ + elem * n_node;
        const sem::Real* element_displacement = displacement + elem * n_node * 3;
        sem::Real* element_residual = residual + elem * n_node * 3;

        for (int i = 0; i < NGLL; ++i) {
            for (int j = 0; j < NGLL; ++j) {
                for (int k = 0; k < NGLL; ++k) {
                    const int n = (i * NGLL + j) * NGLL + k;
                    const sem::Real lambda = elem_lambda[n];
                    const sem::Real mu = elem_mu[n];
                    if (mu <= 0.0)
                        continue;
                    const sem::Real* node_dxi_dx = &elem_dxi_dx[9 * n];

                    sem::Real dudxi[3], dudeta[3], dudzeta[3];
                    compute_reference_gradient(i, j, k, NGLL, derivative_matrix,
                                               element_displacement, dudxi, dudeta, dudzeta);

                    sem::Real displacement_gradient[3][3];
                    transform_to_physical(dudxi, dudeta, dudzeta, node_dxi_dx,
                                          displacement_gradient);

                    sem::Real strain[3][3];
                    compute_strain_tensor(displacement_gradient, strain);
                    sem::Real strain_trace = strain[0][0] + strain[1][1] + strain[2][2];

                    sem::Real stress[3][3];
                    for (int l = 0; l < 3; ++l) {
                        for (int m = 0; m < 3; ++m) {
                            stress[l][m] = 2.0 * mu * strain[l][m];
                        }
                        stress[l][l] += lambda * strain_trace;
                    }
                    scatter_residual(i, j, k, NGLL, stress, node_dxi_dx, derivative_matrix,
                                     weights, jacobian[elem * n_node + n], element_residual);
                }
            }
        }
    }
}

/// Build a random element at polynomial order N.
struct RandomElement {
    int ngll;
    int n_node;
    std::vector<sem::Real> dxi_dx;
    std::vector<sem::Real> jacobian;
    std::vector<sem::Real> vp;
    std::vector<sem::Real> vs;
    std::vector<sem::Real> lambda_;
    std::vector<sem::Real> mu_;
    std::vector<sem::Real> density;
    std::vector<sem::Real> derivative_matrix;
    std::vector<sem::Real> weights;
    std::vector<sem::Real> nodes;

    RandomElement(int N, unsigned seed = 123) : ngll(N + 1), n_node((N + 1) * (N + 1) * (N + 1)) {
        nodes = gll_nodes(N);
        weights = gll_weights(N, nodes);
        derivative_matrix = gll_derivative_matrix(N, nodes);

        dxi_dx.resize(n_node * 9);
        jacobian.resize(n_node);
        vp.resize(n_node);
        vs.resize(n_node);
        density.resize(n_node);

        // Random dxi_dx with positive diagonal (physically plausible)
        random_fill(dxi_dx, seed);
        // Ensure diagonal dominance for invertibility
        for (int n = 0; n < n_node; ++n) {
            dxi_dx[n * 9 + 0] += 3.0;  // dξ/dx
            dxi_dx[n * 9 + 4] += 3.0;  // dη/dy
            dxi_dx[n * 9 + 8] += 3.0;  // dζ/dz
        }

        random_fill(jacobian, seed + 1);
        for (auto& j : jacobian)
            j = std::abs(j) + 0.01;  // ensure positive

        random_fill(vp, seed + 2);
        for (auto& v : vp)
            v = std::abs(v) + 1000.0;  // vp > 1000

        random_fill(vs, seed + 3);
        for (auto& v : vs)
            v = std::abs(v) + 500.0;  // vs > 500

        random_fill(density, seed + 4);
        for (auto& d_mag : density)
            d_mag = std::abs(d_mag) + 1000.0;  // density > 1000

        // Precompute elastic coefficients from Vp, Vs, density
        lambda_.resize(n_node);
        mu_.resize(n_node);
        for (int i = 0; i < n_node; ++i) {
            double vs2 = vs[i] * vs[i];
            double vp2 = vp[i] * vp[i];
            mu_[i] = density[i] * vs2;
            lambda_[i] = density[i] * (vp2 - 2.0 * vs2);
        }
    }
};

}  // anonymous namespace

TEST_CASE("CUDA element residual matches CPU reference — N=3 random", "[element][cuda]") {
    int N = 3;
    RandomElement elem(N, 42);

    std::vector<sem::Real> displacement(elem.n_node * 3, 0.0);
    random_fill(displacement, 99);

    std::vector<sem::Real> residual_cpu(elem.n_node * 3, 0.0);
    std::vector<sem::Real> residual_cuda(elem.n_node * 3, 0.0);

    // CPU reference (inline)
    reference_element_residual(1, elem.dxi_dx.data(), elem.jacobian.data(), elem.lambda_.data(),
                               elem.mu_.data(), elem.derivative_matrix.data(), elem.weights.data(),
                               elem.ngll, displacement.data(), residual_cpu.data());

    // CUDA result
    compute_element_residual(1, elem.dxi_dx.data(), elem.jacobian.data(), elem.lambda_.data(),
                             elem.mu_.data(), elem.derivative_matrix.data(), elem.weights.data(),
                             elem.ngll, displacement.data(), residual_cuda.data());

    check_residual(residual_cpu, residual_cuda);
}

TEST_CASE("CUDA element residual matches CPU reference — N=5 random", "[element][cuda]") {
    int N = 5;
    RandomElement elem(N, 123);

    std::vector<sem::Real> displacement(elem.n_node * 3, 0.0);
    random_fill(displacement, 456);

    std::vector<sem::Real> residual_cpu(elem.n_node * 3, 0.0);
    std::vector<sem::Real> residual_cuda(elem.n_node * 3, 0.0);

    reference_element_residual(1, elem.dxi_dx.data(), elem.jacobian.data(), elem.lambda_.data(),
                               elem.mu_.data(), elem.derivative_matrix.data(), elem.weights.data(),
                               elem.ngll, displacement.data(), residual_cpu.data());

    compute_element_residual(1, elem.dxi_dx.data(), elem.jacobian.data(), elem.lambda_.data(),
                             elem.mu_.data(), elem.derivative_matrix.data(), elem.weights.data(),
                             elem.ngll, displacement.data(), residual_cuda.data());

    check_residual(residual_cpu, residual_cuda);
}

TEST_CASE("CUDA element residual — rigid body translation zero", "[element][cuda]") {
    int N = 3;
    RandomElement elem(N, 77);

    // Uniform translation
    std::vector<sem::Real> displacement(elem.n_node * 3, 0.0);
    for (int i = 0; i < elem.n_node; ++i) {
        displacement[i * 3 + 0] = 1.0;
        displacement[i * 3 + 1] = 2.0;
        displacement[i * 3 + 2] = 3.0;
    }

    std::vector<sem::Real> residual(elem.n_node * 3, 0.0);
    compute_element_residual(1, elem.dxi_dx.data(), elem.jacobian.data(), elem.lambda_.data(),
                             elem.mu_.data(), elem.derivative_matrix.data(), elem.weights.data(),
                             elem.ngll, displacement.data(), residual.data());

    for (size_t i = 0; i < residual.size(); ++i) {
        REQUIRE_THAT(residual[i], WithinAbs(0.0, 1e-5));
    }
}

TEST_CASE("CUDA C-PML timestep updates match CPU reference", "[pml][cpml][cuda]") {
    constexpr int polynomial_order = 2;
    constexpr int ngll = polynomial_order + 1;
    constexpr int n_node = ngll * ngll * ngll;
    constexpr int n_dof = n_node * 3;
    constexpr double solver_dt = 0.002;

    std::vector<sem::Real> nodes = gll_nodes(polynomial_order);
    std::vector<sem::Real> weights = gll_weights(polynomial_order, nodes);
    std::vector<sem::Real> derivative = gll_derivative_matrix(polynomial_order, nodes);
    std::vector<sem::Real> mass(n_node, 1.0);
    std::vector<sem::Real> damping(n_node, 0.0);
    std::vector<sem::Real> dxi_dx(n_node * 9, 0.0);
    std::vector<sem::Real> jacobian(n_node, 1.25);
    std::vector<sem::Real> lambda(n_node, 2.0);
    std::vector<sem::Real> mu(n_node, 1.0);
    std::vector<sem::Real> density(n_node, 2.5);
    std::vector<int32_t> local_cell2rank_node(n_node);
    for (int node_index = 0; node_index < n_node; ++node_index) {
        dxi_dx[node_index * 9 + 0] = 1.0;
        dxi_dx[node_index * 9 + 4] = 1.0;
        dxi_dx[node_index * 9 + 8] = 1.0;
        local_cell2rank_node[node_index] = node_index;
    }

    RankData cpu_part;
    cpu_part.has_cpml = true;
    cpu_part.n_local_cell = 1;
    cpu_part.ngll = ngll;
    cpu_part.local_cell2rank_node = local_cell2rank_node;
    cpu_part.pml_region.assign(1, 1);
    cpu_part.pml_coef_alpha.resize(n_node * 9);
    cpu_part.pml_coef_beta.resize(n_node * 9);
    cpu_part.pml_coef_abar.resize(n_node * 5);
    cpu_part.pml_coef_strain.resize(n_node * 18, 0.0);
    cpu_part.density = density;
    cpu_part.jacobian = jacobian;
    cpu_part.dxi_dx = dxi_dx;
    cpu_part.mass = mass;
    for (int node_index = 0; node_index < n_node; ++node_index) {
        for (int direction = 0; direction < 3; ++direction) {
            int coefficient_offset = node_index * 9 + direction * 3;
            cpu_part.pml_coef_alpha[coefficient_offset + 0] = 0.91;
            cpu_part.pml_coef_alpha[coefficient_offset + 1] = 0.17;
            cpu_part.pml_coef_alpha[coefficient_offset + 2] = -0.08;
            cpu_part.pml_coef_beta[coefficient_offset + 0] = 0.87;
            cpu_part.pml_coef_beta[coefficient_offset + 1] = 0.13;
            cpu_part.pml_coef_beta[coefficient_offset + 2] = -0.04;
        }
        for (int coefficient = 0; coefficient < 5; ++coefficient) {
            cpu_part.pml_coef_abar[node_index * 5 + coefficient] =
                0.01 * static_cast<double>(coefficient + 1);
        }
    }
    cpml_initialize(cpu_part, n_node);
    cpu_part.cpml_wall_nodes = {0, n_node - 1};
    RankData gpu_part = cpu_part;

    std::vector<sem::Real> displacement(n_dof);
    std::vector<sem::Real> velocity(n_dof);
    std::vector<sem::Real> acceleration(n_dof);
    std::vector<sem::Real> displacement_tilde(n_dof);
    for (int dof_index = 0; dof_index < n_dof; ++dof_index) {
        displacement[dof_index] = 0.01 * static_cast<double>(dof_index + 1);
        velocity[dof_index] = -0.02 * static_cast<double>((dof_index % 7) + 1);
        acceleration[dof_index] = 0.03 * static_cast<double>((dof_index % 5) - 2);
        displacement_tilde[dof_index] = displacement[dof_index] + solver_dt * velocity[dof_index] +
                                        0.5 * solver_dt * solver_dt * acceleration[dof_index];
    }

    cpml_save_displ_old(cpu_part, displacement, velocity, acceleration, solver_dt, n_node);
    cpml_save_displ_new(cpu_part, displacement_tilde, velocity, acceleration, solver_dt, n_node);
    cpml_update_displ_memory(cpu_part, n_node);
    cpml_update_strain_memory(cpu_part, derivative.data(), weights.data(), ngll);
    std::vector<sem::Real> cpu_residual(n_dof, 0.0);
    cpml_accel_contribution(cpu_part, displacement_tilde, velocity, acceleration, solver_dt,
                            local_cell2rank_node, weights, cpu_residual, 1, n_node);

    ConfigData config;
    config.n_src_cell = 1;
    CudaDeviceState gpu_state = cuda_allocate_state(
        1, ngll, mass, damping, dxi_dx, jacobian, lambda, mu, derivative.data(), weights.data(),
        config, n_dof, local_cell2rank_node, n_node, mass, damping);
    cuda_upload_cpml_data(gpu_state, gpu_part, n_node);
    cuda_copy_state_from_host(gpu_state, displacement, velocity, acceleration);
    cuda_newmark_predict(gpu_state, solver_dt, 0.0);
    cuda_cpml_update_displ_fields(gpu_state, solver_dt, n_node);
    cuda_cpml_update_displ_memory(gpu_state, n_node);
    cuda_cpml_update_strain_memory(gpu_state, ngll, n_node);
    cuda_zero_residual(gpu_state);
    cuda_cpml_accel_contribution(gpu_state, solver_dt, ngll, n_node);
    cuda_copy_cpml_to_host(gpu_state, gpu_part);
    std::vector<sem::Real> wall_residual(n_dof, 1);
    cuda_copy_residual_from_host(gpu_state, wall_residual.data());
    cuda_zero_wall(gpu_state, gpu_state.d_rank_node_residual);
    cuda_copy_residual_to_host(gpu_state, wall_residual.data());
    for (int index = 0; index < n_dof; ++index)
        REQUIRE(wall_residual[index] == (index >= 3 && index < n_dof - 3));

    std::vector<sem::Real> gpu_residual(n_dof);
    cudaMemcpy(gpu_residual.data(), gpu_state.d_local_cell_residual,
               gpu_residual.size() * sizeof(sem::Real), cudaMemcpyDeviceToHost);
    cuda_free_state(gpu_state);

    auto require_vectors_equal = [](const std::vector<sem::Real>& cpu_values,
                                    const std::vector<sem::Real>& gpu_values) {
        REQUIRE(cpu_values.size() == gpu_values.size());
        for (size_t value_index = 0; value_index < cpu_values.size(); ++value_index) {
            REQUIRE_THAT(
                gpu_values[value_index],
                WithinAbs(cpu_values[value_index], sem::single_precision ? 2e-6 : 1.0e-12));
        }
    };
    require_vectors_equal(cpu_part.pml_displ_old, gpu_part.pml_displ_old);
    require_vectors_equal(cpu_part.pml_displ_new, gpu_part.pml_displ_new);
    require_vectors_equal(cpu_part.rmemory_displ, gpu_part.rmemory_displ);
    require_vectors_equal(cpu_part.rmemory_strain, gpu_part.rmemory_strain);
    require_vectors_equal(cpu_residual, gpu_residual);
}
