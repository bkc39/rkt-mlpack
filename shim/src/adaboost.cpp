#include <cstdint>

#include "boosted.hpp"
#include "checks.hpp"
#include "flat_trees.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

int mlpackrkt_adaboost_fit(mlpackrkt_call* call,
                           const mlpackrkt_adaboost_options*, const double*,
                           const int64_t*, mlpackrkt_trees**, int64_t*,
                           int64_t*) {
  return mlpackrkt::guarded(call,
                            [&] { mlpackrkt::require(false, "not yet"); });
}

int mlpackrkt_adaboost_weights(mlpackrkt_call* call, const mlpackrkt_trees*,
                               double*) {
  return mlpackrkt::guarded(call,
                            [&] { mlpackrkt::require(false, "not yet"); });
}

int mlpackrkt_adaboost_predict(mlpackrkt_call* call, const mlpackrkt_boosted*,
                               const double*, int64_t, int64_t, int64_t*,
                               double*) {
  return mlpackrkt::guarded(call,
                            [&] { mlpackrkt::require(false, "not yet"); });
}
