// Single-rank analytical verification. Exchange arrays directly with the Python parent.
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "sem/record.hpp"
#include "sem/solver.hpp"
#ifndef SEM_NO_MPI
#include <mpi.h>
#endif

int main(int argc, char** argv) {
    const bool stations_only = argc == 3 && std::string(argv[2]) == "--stations-only";
    if (argc != 2 && !stations_only)
        return 1;
    const int channel = std::stoi(argv[1]);
    auto* input = fdopen(channel, "rb");
    auto* output = fdopen(dup(channel), "wb");
    if (!input || !output)
        return 1;
#ifndef SEM_NO_MPI
    MPI_Init(&argc, &argv);
#endif
    sem::RunOptions options;
    options.initialize = [&](auto& displacement, auto& velocity, auto& acceleration, auto& memory,
                             auto& strain) {
        for (auto* field : {&displacement, &velocity, &acceleration, &memory, &strain}) {
            std::vector<double> values(field->size());
            if (fread(values.data(), sizeof(double), values.size(), input) != values.size())
                throw std::runtime_error("Incomplete initial field");
            std::copy(values.begin(), values.end(), field->begin());
        }
    };
    if (!stations_only) {
        options.observe_final = [&](const sem::WavefieldStepData& fields, size_t nodes,
                                    size_t local_nodes) {
            auto send_field = [&](const sem::Real* field, size_t count) {
                if (!field)
                    throw std::runtime_error("Missing diagnostic field");
                std::vector<double> values(field, field + count);
                if (fwrite(values.data(), sizeof(double), count, output) != count)
                    throw std::runtime_error("Incomplete final field");
            };
            send_field(fields.displacement, 3 * nodes);
            send_field(fields.velocity, 3 * nodes);
            send_field(fields.strain, 6 * local_nodes);
            send_field(fields.stress, 6 * local_nodes);
            send_field(fields.pressure, local_nodes);
            fflush(output);
        };
    }
    const int status = sem::run_forward(options);
    fclose(input);
    fclose(output);
#ifndef SEM_NO_MPI
    MPI_Finalize();
#endif
    return status;
}
