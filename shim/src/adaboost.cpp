#include <stdexcept>

#include "guarded.hpp"
#include "mlpackrkt.h"

int mlpackrkt_adaboost_fit(mlpackrkt_call* call,
                           const mlpackrkt_adaboost_options*, const double*,
                           const int64_t*, mlpackrkt_adaboost**, int64_t*,
                           int64_t*) {
  return mlpackrkt::guarded(call,
                            [] { throw std::logic_error("unimplemented"); });
}

int mlpackrkt_adaboost_weights(mlpackrkt_call* call, const mlpackrkt_adaboost*,
                               double*) {
  return mlpackrkt::guarded(call,
                            [] { throw std::logic_error("unimplemented"); });
}

int mlpackrkt_adaboost_predict(mlpackrkt_call* call, const mlpackrkt_adaboost*,
                               const double*, int64_t, int64_t, int64_t*,
                               double*) {
  return mlpackrkt::guarded(call,
                            [] { throw std::logic_error("unimplemented"); });
}

void mlpackrkt_adaboost_free(mlpackrkt_adaboost*) {}
