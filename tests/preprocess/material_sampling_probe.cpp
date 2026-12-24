#include <iostream>

#include "material_sampling.hpp"

using namespace sem::sampling;

template <int field>
void evaluate(std::size_t count, const double* x, const double* y, const double* z,
              double* result) {
    for (std::size_t i = 0; i < count; ++i) {
        const double depth = z[i] - 0.25 * x[i] * y[i] - 0.5 * x[i];
        if constexpr (field == 0)
            result[i] = depth <= 1e-6 ? 1500 : 3000 + 1000 * depth * depth;
        if constexpr (field == 1)
            result[i] = x[i] > 0 && y[i] > 0 && depth > 1e-6 ? 4000 : 2000;
        if constexpr (field == 2)
            result[i] = 2500 + x[i] + std::abs(y[i]) + z[i] * z[i];
    }
}

int main() {
    std::vector<double> nodes(5), coords(8 * 125 * 3);
    for (auto* data : {&nodes, &coords})
        if (!std::cin.read(reinterpret_cast<char*>(data->data()), data->size() * sizeof(double)))
            return 1;
    std::array<std::vector<double>, 3> axes, values;
    for (std::size_t i = 0; i < coords.size(); ++i)
        axes[i % 3].push_back(coords[i]);
    std::array<Evaluate, 3> callbacks{evaluate<0>, evaluate<1>, evaluate<2>};
    for (int i = 0; i < 3; ++i) {
        values[i].resize(axes[0].size());
        callbacks[i](axes[0].size(), axes[0].data(), axes[1].data(), axes[2].data(),
                     values[i].data());
    }
    correct_faces(coords, nodes, callbacks,
                  {values[0].data(), values[1].data(), values[2].data()});
    for (const auto& field : values)
        std::cout.write(reinterpret_cast<const char*>(field.data()),
                        field.size() * sizeof(double));
}
