// Compile with the selected case directory on the include path.
#include <iomanip>
#include <iostream>

#include "config_user.cpp"

using namespace sem::benchmark;

void write_material(const sem::Config& config) {
    const auto upper = material(0);
    const auto lower = material(config.lz_m);
    std::cout << "interface_depth_m = " << interface_depth_m << '\n'
              << "def vp_m_s(x, y, z): return np.where(z <= interface_depth_m, " << upper.vp_m_s
              << ", " << lower.vp_m_s << ")\n"
              << "def vs_m_s(x, y, z): return np.where(z <= interface_depth_m, " << upper.vs_m_s
              << ", " << lower.vs_m_s << ")\n"
              << "def density_kg_m3(x, y, z): return np.where(z <= interface_depth_m, "
              << upper.density_kg_m3 << ", " << lower.density_kg_m3 << ")\n";
#if defined(LOH3) || defined(BULK_LOSS)
#ifdef LOH3
    const auto loss = attenuation(0);
    std::cout << "def q_mu(z): return np.where(z <= interface_depth_m, " << loss.q_mu << ", "
              << attenuation(config.lz_m).q_mu << ")\n";
#else
    const auto loss = bulk_loss;
    std::cout << "q_mu = " << loss.q_mu << '\n';
#endif
    std::cout << "q_kappa = " << loss.q_kappa << "\nn_sls = " << loss.n_sls
              << "\nattenuation_reference_frequency_hz = " << loss.reference_frequency_hz << '\n';
#endif
}

int main() {
    const auto config = sem::get_config();
    std::cout << std::setprecision(17)
              << "import numpy as np\ntitle = " << std::quoted(config.title) << '\n';
#define FIELD(name) std::cout << #name " = " << config.name << '\n'
    FIELD(nx_elements);
    FIELD(ny_elements);
    FIELD(polynomial_order);
    FIELD(output_dt_s);
    FIELD(total_duration_s);
    FIELD(cfl_safety);
    FIELD(log_stride);
    FIELD(restart_dt_s);
    FIELD(storage_limit_gb);
    FIELD(n_ranks);
    FIELD(source_x_m);
    FIELD(source_y_m);
    FIELD(source_z_m);
    FIELD(source_force_amplitude_n);
    FIELD(f0_for_pml_hz);
#undef FIELD
    std::cout << "lx, ly, lz = " << config.lx_m << ", " << config.ly_m << ", " << config.lz_m
              << "\nnz_elements = round(lz * nx_elements / lx)\nsnapshot_precision = 'float"
              << 8 * config.snapshot_precision_bytes << "'\n"
              << "source_force_vector = [" << config.source_force_vector[0] << ", "
              << config.source_force_vector[1] << ", " << config.source_force_vector[2] << "]\n"
              << "wavefield_output = {'enabled': "
              << (config.wavefield_output.enabled ? "True" : "False")
              << ", 'fields': ['displacement', 'velocity'], 'dt_s': "
              << config.wavefield_output.dt_s << ", 'precision': '"
              << config.wavefield_output.precision
              << "', 'include_pml': " << (config.wavefield_output.include_pml ? "True" : "False")
              << "}\n"
              << "pml_thickness = dict(xmin=" << config.pml_xmin << ", xmax=" << config.pml_xmax
              << ", ymin=" << config.pml_ymin << ", ymax=" << config.pml_ymax
              << ", zmin=" << config.pml_zmin << ", zmax=" << config.pml_zmax << ")\n"
              << "def stf_func(time_s):\n    phase = np.pi * (time_s - " << peak_time_s
              << ")\n    return source_force_amplitude_n * (1 - 2*phase**2) * np.exp(-phase**2)\n";
    write_material(config);
}
