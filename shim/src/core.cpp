#include <omp.h>

#include <mlpack/core/util/version.hpp>
#include <string>

#include "mlpackrkt.h"

int64_t mlpackrkt_abi_version(void) {
  return MLPACKRKT_ABI_VERSION;
}

int64_t mlpackrkt_default_threads(void) {
  return omp_get_max_threads();
}

const char* mlpackrkt_mlpack_version(void) {
  static const std::string version = std::to_string(MLPACK_VERSION_MAJOR) +
                                     "." +
                                     std::to_string(MLPACK_VERSION_MINOR) +
                                     "." + std::to_string(MLPACK_VERSION_PATCH);
  return version.c_str();
}
