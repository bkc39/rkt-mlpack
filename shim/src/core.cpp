#include <mlpack/core/util/version.hpp>
#include <string>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "threads.hpp"

int64_t mlpackrkt_abi_version(void) {
  return MLPACKRKT_ABI_VERSION;
}

int64_t mlpackrkt_default_threads(void) {
  return mlpackrkt::most_threads();
}

const char* mlpackrkt_mlpack_version(void) {
  static const std::string version = std::to_string(MLPACK_VERSION_MAJOR) +
                                     "." +
                                     std::to_string(MLPACK_VERSION_MINOR) +
                                     "." + std::to_string(MLPACK_VERSION_PATCH);
  return version.c_str();
}

int mlpackrkt_team_size(mlpackrkt_call* call, int64_t* size) {
  return mlpackrkt::guarded(call, [&] {
    mlpackrkt::require(call->threads >= 1, "threads: expected at least 1");
    int64_t members = 0;
#pragma omp parallel reduction(+ : members)
    members += 1;
    *size = members;
  });
}
