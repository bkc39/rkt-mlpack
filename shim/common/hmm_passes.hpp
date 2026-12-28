#pragma once

#include <cstddef>
#include <cstdint>

#include "mlpackrkt.h"

namespace mlpackrkt {

struct progress {
  size_t steps = 0;
  bool converged = false;
  double log_likelihood = 0;
};

struct answers {
  int64_t* states;
  double* path_log_probability;
  double* probabilities;
  double* log_likelihood;
};

// For a type of emission E. hmm_passes_impl.hpp defines them, and src/ has one
// file for each kind of state, since every E costs the compiler much memory.
template <class E>
progress fit_hmm(const mlpackrkt_hmm_options& o,
                 const mlpackrkt_sequences& given, const int64_t* states,
                 const mlpackrkt_hmm& m);

template <class E>
void predict_hmm(const mlpackrkt_hmm& m, const mlpackrkt_sequences& given,
                 const answers& out);

template <class E>
void sample_hmm(const mlpackrkt_hmm& m, size_t count, double* rows,
                int64_t* symbols, int64_t* states);

}  // namespace mlpackrkt
