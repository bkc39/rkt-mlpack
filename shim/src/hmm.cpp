#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "checks.hpp"
#include "emissions.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "hmm_passes.hpp"
#include "mixture_emission.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

using mlpackrkt::categorical_emission;
using mlpackrkt::diagonal;
using mlpackrkt::full;
using mlpackrkt::gaussian_emission;
using mlpackrkt::mixture_emission;
using mlpackrkt::require;
using mlpackrkt::thread_count;

void require_symbols(const mlpackrkt_sequences& x) {
  for (int64_t row = 0; row < x.n_rows; ++row)
    require(0 <= x.symbols[row] && x.symbols[row] < x.n_features,
            "X: expected symbols from 0 to " +
                std::to_string(x.n_features - 1) + ", got " +
                std::to_string(x.symbols[row]) + " at element " +
                std::to_string(row));
}

void require_sequences(const mlpackrkt_sequences& x, const mlpackrkt_hmm& m) {
  require(x.n_features == m.n_features,
          "X: expected " + std::to_string(m.n_features) + " columns, got " +
              std::to_string(x.n_features));
  require((m.emission == MLPACKRKT_HMM_CATEGORICAL ? x.symbols != nullptr
                                                   : x.rows != nullptr) &&
              !(x.symbols && x.rows),
          "X: expected symbols for a categorical model, and rows for others");
  require(x.n_rows >= 1, "X: expected at least 1 row, got 0");
  int64_t sum = 0;
  for (int64_t s = 0; s < x.n_sequences; ++s) {
    require(1 <= x.lengths[s] && x.lengths[s] <= x.n_rows - sum,
            "lengths: expected lengths of at least 1 with the sum of the rows");
    sum += x.lengths[s];
  }
  require(sum == x.n_rows,
          "lengths: expected lengths of at least 1 with the sum of the rows");
  if (x.symbols)
    require_symbols(x);
}

void require_model(const mlpackrkt_hmm& m) {
  require(m.emission == MLPACKRKT_HMM_FULL ||
              m.emission == MLPACKRKT_HMM_DIAGONAL ||
              m.emission == MLPACKRKT_HMM_CATEGORICAL,
          "emission: expected a kind from 0 to 2");
  require(m.n_components >= 1, "n-components: expected at least 1");
  require(m.n_features >= 1, "n-features: expected at least 1");
  require(m.n_mix >= 1, "n-mix: expected at least 1");
  require(m.weights ? m.emission != MLPACKRKT_HMM_CATEGORICAL : m.n_mix == 1,
          "weights: expected them for mixtures alone");
}

template <class E>
struct type_of {
  using type = E;
};

template <class Body>
auto with_emission(const mlpackrkt_hmm& m, Body&& body) {
  switch (m.emission) {
    case MLPACKRKT_HMM_FULL:
      if (m.weights)
        return body(type_of<mixture_emission<full>>{});
      return body(type_of<gaussian_emission<full>>{});
    case MLPACKRKT_HMM_DIAGONAL:
      if (m.weights)
        return body(type_of<mixture_emission<diagonal>>{});
      return body(type_of<gaussian_emission<diagonal>>{});
    default:
      return body(type_of<categorical_emission>{});
  }
}

}  // namespace

int mlpackrkt_hmm_fit(mlpackrkt_call* call,
                      const mlpackrkt_hmm_options* options,
                      const mlpackrkt_sequences* x, const int64_t* states,
                      const mlpackrkt_hmm* model, double* log_likelihood,
                      int64_t* n_iter, int64_t* converged) {
  return mlpackrkt::guarded(call, [&] {
    const mlpackrkt_hmm_options& o = *options;
    require_model(*model);
    require_sequences(*x, *model);
    require(o.n_iter >= 0, "n-iter: expected at least 0");
    require(o.tol >= 0 && std::isfinite(o.tol),
            "tol: expected a finite number of at least 0");
    require(o.reg_covar >= 0 && std::isfinite(o.reg_covar),
            "reg-covar: expected a finite number of at least 0");
    require(!(o.given && states), "states: expected none with a start");
    if (x->rows) {
      const auto rows =
          mlpackrkt::borrow_rows(x->rows, static_cast<size_t>(x->n_rows),
                                 static_cast<size_t>(x->n_features));
      mlpackrkt::require_summable(rows.points, rows.points, "X");
      require(o.given || states || model->n_components <= x->n_rows,
              "n-components: expected at most the rows of X");
    }
    with_emission(*model, [&](auto kind) {
      using emission = typename decltype(kind)::type;
      const auto made = mlpackrkt::fit_hmm<emission>(o, *x, states, *model);
      *log_likelihood = made.log_likelihood;
      *n_iter = static_cast<int64_t>(made.steps);
      *converged = made.converged ? 1 : 0;
    });
  });
}

int mlpackrkt_hmm_predict(mlpackrkt_call* call, const mlpackrkt_hmm* model,
                          const mlpackrkt_sequences* x, int64_t* states,
                          double* path_log_probability, double* probabilities,
                          double* log_likelihood) {
  return mlpackrkt::guarded(call, [&] {
    require_model(*model);
    require_sequences(*x, *model);
    if (x->rows)
      mlpackrkt::require_finite(
          mlpackrkt::borrow_rows(x->rows, static_cast<size_t>(x->n_rows),
                                 static_cast<size_t>(x->n_features))
              .points,
          "X");
    const thread_count alone(1);
    with_emission(*model, [&](auto kind) {
      mlpackrkt::predict_hmm<typename decltype(kind)::type>(
          *model, *x,
          {states, path_log_probability, probabilities, log_likelihood});
    });
  });
}

int mlpackrkt_hmm_sample(mlpackrkt_call* call, const mlpackrkt_hmm* model,
                         int64_t random_state, int64_t n, double* rows,
                         int64_t* symbols, int64_t* states) {
  return mlpackrkt::guarded(call, [&] {
    require_model(*model);
    require(n >= 1, "n-samples: expected at least 1");
    const thread_count alone(1);
    mlpackrkt::seed_every_thread(static_cast<size_t>(random_state));
    with_emission(*model, [&](auto kind) {
      mlpackrkt::sample_hmm<typename decltype(kind)::type>(
          *model, static_cast<size_t>(n), rows, symbols, states);
    });
  });
}
