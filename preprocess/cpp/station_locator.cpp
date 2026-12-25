/// station_locator.cpp — find containing elements and precompute station weights
///
/// Exact C++ port of preprocess/station_locator.py.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "sem_config.hpp"

namespace sem {
namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Arr8x3 = Eigen::Matrix<double, 8, 3>;

std::vector<double> gll_points(int poly_order) {
    int count = poly_order + 1;
    std::vector<double> points(count);
    if (count == 1) {
        points[0] = 0.0;
        return points;
    }
    if (count == 2) {
        points[0] = -1.0;
        points[1] = 1.0;
        return points;
    }
    points[0] = -1.0;
    points[count - 1] = 1.0;
    for (int i = 1; i < count - 1; ++i) {
        points[i] = -std::cos(M_PI * i / poly_order);
    }
    for (int iter = 0; iter < 30; ++iter) {
        double max_delta = 0.0;
        for (int i = 1; i < count - 1; ++i) {
            double coord = points[i];
            double poly_prev = 1.0;
            double poly_curr = coord;
            for (int k = 2; k <= poly_order; ++k) {
                double poly_next =
                    ((2.0 * k - 1.0) * coord * poly_curr - (k - 1.0) * poly_prev) / k;
                poly_prev = poly_curr;
                poly_curr = poly_next;
            }
            double coord_sq = coord * coord;
            double deriv1 = poly_order * (coord * poly_curr - poly_prev) / (coord_sq - 1.0);
            double deriv2 = (2.0 * coord * deriv1 - poly_order * (poly_order + 1.0) * poly_curr) /
                            (1.0 - coord_sq);
            double delta = deriv1 / deriv2;
            points[i] -= delta;
            max_delta = std::max(max_delta, std::abs(delta));
        }
        if (max_delta < 1e-15)
            break;
    }
    return points;
}

const Arr8x3& hex_corners() {
    static const Arr8x3 corners = (Arr8x3() << -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1,
                                   1, 1, -1, 1, 1, 1, 1, -1, 1, 1)
                                      .finished();
    return corners;
}

bool newton_find_xi(const Vec3& target, const Arr8x3& corners, Vec3& xi_out, int max_iter = 50,
                    double tol = 1e-12) {
    Vec3 xi_vec(0.0, 0.0, 0.0);
    const auto& ref = hex_corners();
    bool converged = false;
    for (int iter = 0; iter < max_iter; ++iter) {
        Eigen::Matrix<double, 8, 1> shape;
        Eigen::Matrix<double, 8, 3> shape_deriv;
        for (int corner = 0; corner < 8; ++corner) {
            double ref_x = ref(corner, 0), ref_y = ref(corner, 1), ref_z = ref(corner, 2);
            shape(corner) = 0.125 * (1 + ref_x * xi_vec[0]) * (1 + ref_y * xi_vec[1]) *
                            (1 + ref_z * xi_vec[2]);
            shape_deriv(corner, 0) =
                0.125 * ref_x * (1 + ref_y * xi_vec[1]) * (1 + ref_z * xi_vec[2]);
            shape_deriv(corner, 1) =
                0.125 * (1 + ref_x * xi_vec[0]) * ref_y * (1 + ref_z * xi_vec[2]);
            shape_deriv(corner, 2) =
                0.125 * (1 + ref_x * xi_vec[0]) * (1 + ref_y * xi_vec[1]) * ref_z;
        }
        Vec3 current = corners.transpose() * shape;
        Mat3 jacobian = corners.transpose() * shape_deriv;
        if (std::abs(jacobian.determinant()) < 1e-30)
            return false;
        Vec3 delta = jacobian.colPivHouseholderQr().solve(target - current);
        xi_vec += delta;
        if (delta.norm() < tol) {
            converged = true;
            break;
        }
    }
    if (!converged)
        return false;
    constexpr double margin = 1e-8;
    if (xi_vec[0] < -(1.0 + margin) || xi_vec[0] > 1.0 + margin || xi_vec[1] < -(1.0 + margin) ||
        xi_vec[1] > 1.0 + margin || xi_vec[2] < -(1.0 + margin) || xi_vec[2] > 1.0 + margin) {
        return false;
    }
    xi_out = xi_vec;
    return true;
}

void lagrange_basis_and_deriv(double xi_eval, const std::vector<double>& nodes,
                              std::vector<double>& values, std::vector<double>& derivs) {
    int count = static_cast<int>(nodes.size());
    values.assign(count, 1.0);
    derivs.assign(count, 0.0);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (i != j)
                values[i] *= (xi_eval - nodes[j]) / (nodes[i] - nodes[j]);
        }
        double total = 0.0;
        for (int m = 0; m < count; ++m) {
            if (m == i)
                continue;
            double product = 1.0 / (nodes[i] - nodes[m]);
            for (int k = 0; k < count; ++k) {
                if (k == i || k == m)
                    continue;
                product *= (xi_eval - nodes[k]) / (nodes[i] - nodes[k]);
            }
            total += product;
        }
        derivs[i] = total;
    }
}

Mat3 inverse_jacobian_phys(const Vec3& xi_vec, const Arr8x3& corners) {
    const auto& ref = hex_corners();
    Eigen::Matrix<double, 8, 3> shape_deriv;
    for (int corner = 0; corner < 8; ++corner) {
        double ref_x = ref(corner, 0), ref_y = ref(corner, 1), ref_z = ref(corner, 2);
        shape_deriv(corner, 0) = 0.125 * ref_x * (1 + ref_y * xi_vec[1]) * (1 + ref_z * xi_vec[2]);
        shape_deriv(corner, 1) = 0.125 * (1 + ref_x * xi_vec[0]) * ref_y * (1 + ref_z * xi_vec[2]);
        shape_deriv(corner, 2) = 0.125 * (1 + ref_x * xi_vec[0]) * (1 + ref_y * xi_vec[1]) * ref_z;
    }
    // jacobian_phys(a, m) = dx_a / dxi_m => inverse(m, a) = dxi_m / dx_a
    Mat3 jacobian_phys = corners.transpose() * shape_deriv;
    return jacobian_phys.inverse();
}

}  // namespace

StationLocationResult locate_stations(const std::vector<StationSpec>& stations,
                                      const double* gll_coords_flat, const double* vp_flat,
                                      const double* vs_flat, const double* density_flat,
                                      int n_cell, int ngll, const int* is_pml) {
    StationLocationResult result;
    const int n_node = ngll * ngll * ngll;
    result.n_stations = static_cast<int>(stations.size());
    result.n_node = n_node;
    if (stations.empty())
        return result;

    // Precompute per-element AABBs once.
    std::vector<double> xmin(n_cell), xmax(n_cell), ymin(n_cell), ymax(n_cell), zmin(n_cell),
        zmax(n_cell);
    double dom_xmin = std::numeric_limits<double>::infinity();
    double dom_xmax = -std::numeric_limits<double>::infinity();
    double dom_ymin = std::numeric_limits<double>::infinity();
    double dom_ymax = -std::numeric_limits<double>::infinity();
    double dom_zmin = std::numeric_limits<double>::infinity();
    double dom_zmax = -std::numeric_limits<double>::infinity();
    for (int cell = 0; cell < n_cell; ++cell) {
        const double* ec = gll_coords_flat + static_cast<size_t>(cell) * n_node * 3;
        double lx0 = std::numeric_limits<double>::infinity(),
               lx1 = -std::numeric_limits<double>::infinity();
        double ly0 = std::numeric_limits<double>::infinity(),
               ly1 = -std::numeric_limits<double>::infinity();
        double lz0 = std::numeric_limits<double>::infinity(),
               lz1 = -std::numeric_limits<double>::infinity();
        for (int n = 0; n < n_node; ++n) {
            lx0 = std::min(lx0, ec[n * 3 + 0]);
            lx1 = std::max(lx1, ec[n * 3 + 0]);
            ly0 = std::min(ly0, ec[n * 3 + 1]);
            ly1 = std::max(ly1, ec[n * 3 + 1]);
            lz0 = std::min(lz0, ec[n * 3 + 2]);
            lz1 = std::max(lz1, ec[n * 3 + 2]);
        }
        xmin[cell] = lx0;
        xmax[cell] = lx1;
        ymin[cell] = ly0;
        ymax[cell] = ly1;
        zmin[cell] = lz0;
        zmax[cell] = lz1;
        dom_xmin = std::min(dom_xmin, lx0);
        dom_xmax = std::max(dom_xmax, lx1);
        dom_ymin = std::min(dom_ymin, ly0);
        dom_ymax = std::max(dom_ymax, ly1);
        dom_zmin = std::min(dom_zmin, lz0);
        dom_zmax = std::max(dom_zmax, lz1);
    }
    const double span =
        std::max({dom_xmax - dom_xmin, dom_ymax - dom_ymin, dom_zmax - dom_zmin, 1.0});
    const double margin = 1e-8 * span;
    const auto gll_pts = gll_points(ngll - 1);

    result.names.reserve(stations.size());
    result.coords.reserve(stations.size() * 3);
    result.allow_pml.reserve(stations.size());
    result.canonical_cell_ids.reserve(stations.size());
    result.canonical_xi.reserve(stations.size() * 3);
    result.canonical_weights.reserve(stations.size() * n_node);

    struct Hit {
        int cell_id;
        Vec3 xi_clamped;
        Arr8x3 corners;
    };

    for (size_t station_idx = 0; station_idx < stations.size(); ++station_idx) {
        const auto& spec = stations[station_idx];
        Vec3 target(spec.x_m, spec.y_m, spec.z_m);
        result.names.push_back(spec.name);
        result.coords.push_back(spec.x_m);
        result.coords.push_back(spec.y_m);
        result.coords.push_back(spec.z_m);
        result.allow_pml.push_back(spec.allow_pml ? 1 : 0);

        std::vector<Hit> hits;
        const int last = ngll - 1;
        for (int cell = 0; cell < n_cell; ++cell) {
            if (is_pml != nullptr && is_pml[cell] != 0 && !spec.allow_pml)
                continue;
            if (target[0] < xmin[cell] - margin || target[0] > xmax[cell] + margin ||
                target[1] < ymin[cell] - margin || target[1] > ymax[cell] + margin ||
                target[2] < zmin[cell] - margin || target[2] > zmax[cell] + margin)
                continue;
            const double* ec = gll_coords_flat + static_cast<size_t>(cell) * n_node * 3;
            auto node_vec = [&](int i, int j, int k) -> Vec3 {
                int off = ((i * ngll + j) * ngll + k) * 3;
                return Vec3(ec[off], ec[off + 1], ec[off + 2]);
            };
            Arr8x3 corners;
            corners.row(0) = node_vec(0, 0, 0);
            corners.row(1) = node_vec(last, 0, 0);
            corners.row(2) = node_vec(last, last, 0);
            corners.row(3) = node_vec(0, last, 0);
            corners.row(4) = node_vec(0, 0, last);
            corners.row(5) = node_vec(last, 0, last);
            corners.row(6) = node_vec(last, last, last);
            corners.row(7) = node_vec(0, last, last);

            Vec3 xi_vec;
            if (!newton_find_xi(target, corners, xi_vec))
                continue;
            for (int d = 0; d < 3; ++d)
                xi_vec[d] = std::max(-1.0, std::min(1.0, xi_vec[d]));
            hits.push_back({cell, xi_vec, corners});
        }

        if (hits.empty()) {
            fprintf(stderr, "ERROR: station '%s' at (%g,%g,%g) not found in allowed elements\n",
                    spec.name.c_str(), spec.x_m, spec.y_m, spec.z_m);
            std::exit(1);
        }
        std::sort(hits.begin(), hits.end(),
                  [](const Hit& left, const Hit& right) { return left.cell_id < right.cell_id; });

        // Canonical cell for continuous fields
        {
            const Hit& canon = hits.front();
            result.canonical_cell_ids.push_back(canon.cell_id);
            result.canonical_xi.push_back(canon.xi_clamped[0]);
            result.canonical_xi.push_back(canon.xi_clamped[1]);
            result.canonical_xi.push_back(canon.xi_clamped[2]);
            std::vector<double> lx, ly, lz, dlx, dly, dlz;
            lagrange_basis_and_deriv(canon.xi_clamped[0], gll_pts, lx, dlx);
            lagrange_basis_and_deriv(canon.xi_clamped[1], gll_pts, ly, dly);
            lagrange_basis_and_deriv(canon.xi_clamped[2], gll_pts, lz, dlz);
            for (int i = 0; i < ngll; ++i)
                for (int j = 0; j < ngll; ++j)
                    for (int k = 0; k < ngll; ++k)
                        result.canonical_weights.push_back(lx[i] * ly[j] * lz[k]);
        }

        // One strain entry per containing element
        for (const Hit& hit : hits) {
            std::vector<double> lx, ly, lz, dlx, dly, dlz;
            lagrange_basis_and_deriv(hit.xi_clamped[0], gll_pts, lx, dlx);
            lagrange_basis_and_deriv(hit.xi_clamped[1], gll_pts, ly, dly);
            lagrange_basis_and_deriv(hit.xi_clamped[2], gll_pts, lz, dlz);
            Mat3 inv_jac = inverse_jacobian_phys(hit.xi_clamped, hit.corners);

            Vec3 centroid = hit.corners.colwise().mean();
            result.strain_station_index.push_back(static_cast<int32_t>(station_idx));
            result.strain_cell_ids.push_back(hit.cell_id);
            result.strain_xi.push_back(hit.xi_clamped[0]);
            result.strain_xi.push_back(hit.xi_clamped[1]);
            result.strain_xi.push_back(hit.xi_clamped[2]);
            result.strain_cell_centroids.push_back(centroid[0]);
            result.strain_cell_centroids.push_back(centroid[1]);
            result.strain_cell_centroids.push_back(centroid[2]);

            double vp_val = 0.0, vs_val = 0.0, density_val = 0.0;
            const size_t base = static_cast<size_t>(hit.cell_id) * n_node;
            for (int i = 0; i < ngll; ++i) {
                for (int j = 0; j < ngll; ++j) {
                    for (int k = 0; k < ngll; ++k) {
                        const int local_node = (i * ngll + j) * ngll + k;
                        const double weight = lx[i] * ly[j] * lz[k];
                        result.strain_weights.push_back(weight);
                        const Vec3 dphi_ref(dlx[i] * ly[j] * lz[k], lx[i] * dly[j] * lz[k],
                                            lx[i] * ly[j] * dlz[k]);
                        const Vec3 dphi_dx = inv_jac.transpose() * dphi_ref;
                        result.strain_grad_weights.push_back(dphi_dx[0]);
                        result.strain_grad_weights.push_back(dphi_dx[1]);
                        result.strain_grad_weights.push_back(dphi_dx[2]);
                        vp_val += weight * vp_flat[base + local_node];
                        vs_val += weight * vs_flat[base + local_node];
                        density_val += weight * density_flat[base + local_node];
                    }
                }
            }
            result.strain_vp_m_s.push_back(vp_val);
            result.strain_vs_m_s.push_back(vs_val);
            result.strain_density_kg_m3.push_back(density_val);
        }
    }

    result.n_strain_entries = static_cast<int>(result.strain_cell_ids.size());
    return result;
}

}  // namespace sem
