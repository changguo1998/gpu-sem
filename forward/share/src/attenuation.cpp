/**
 * @file attenuation.cpp
 * @brief SLS viscoelastic attenuation — precomputation and memory update.
 */

#include "sem/attenuation.hpp"

namespace SLS {

void precompute_sls_coefficients(const sem::Real* tau_sigma, const sem::Real* tau_epsilon_mu,
                                 const sem::Real* tau_epsilon_kappa, int n_node,
                                 sem::Real solver_dt, sem::Real* decay, sem::Real* forcing_mu,
                                 sem::Real* forcing_kappa) {
    for (int node = 0; node < n_node; ++node) {
        double ratio_sum_mu = 0.0;
        double ratio_sum_kappa = 0.0;
        for (int mechanism = 0; mechanism < N_SLS; ++mechanism) {
            const size_t offset = tau_offset(node, mechanism);
            ratio_sum_mu += tau_epsilon_mu[offset] / tau_sigma[offset];
            ratio_sum_kappa += tau_epsilon_kappa[offset] / tau_sigma[offset];
        }

        for (int mechanism = 0; mechanism < N_SLS; ++mechanism) {
            const size_t offset = tau_offset(node, mechanism);
            const double tau_s = tau_sigma[offset];
            const double step_ratio = solver_dt / tau_s;
            const double decay_factor = std::exp(-step_ratio);
            const double previous_time_weight = (1.0 - decay_factor) / step_ratio - decay_factor;
            const double current_time_weight = 1.0 - (1.0 - decay_factor) / step_ratio;

            const double weight_mu = (tau_epsilon_mu[offset] / tau_s - 1.0) / ratio_sum_mu;
            const double weight_kappa =
                (tau_epsilon_kappa[offset] / tau_s - 1.0) / ratio_sum_kappa;

            decay[coef_offset(node, mechanism)] = decay_factor;
            forcing_mu[forcing_offset(node, mechanism, 0)] = weight_mu * previous_time_weight;
            forcing_mu[forcing_offset(node, mechanism, 1)] = weight_mu * current_time_weight;
            forcing_kappa[forcing_offset(node, mechanism, 0)] =
                weight_kappa * previous_time_weight;
            forcing_kappa[forcing_offset(node, mechanism, 1)] = weight_kappa * current_time_weight;
        }
    }
}

}  // namespace SLS
