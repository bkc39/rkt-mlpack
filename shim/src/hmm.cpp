#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/hmm.hpp>
#include <string>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "emissions.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "kmeans.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

using mlpackrkt::categorical_emission;
using mlpackrkt::diagonal;
using mlpackrkt::gaussian_emission;
using mlpackrkt::require;
using mlpackrkt::seed_every_thread;
using mlpackrkt::thread_count;
using mlpackrkt::training_clock;

using state_path = arma::Row<size_t>;
using full = mlpackrkt::reached_or_not;

// mlpack's limit on the steps of one call to train.
constexpr size_t kMostSteps = 1000;
constexpr double kEpsilon = std::numeric_limits<double>::epsilon();

// A column for each row of X. Without a move, which would copy what an alias
// holds.
struct sequences {
  arma::mat symbols;
  std::vector<arma::mat> each;

  explicit sequences(const mlpackrkt_sequences& x) {
    const auto rows = static_cast<size_t>(x.n_rows);
    const auto features = static_cast<size_t>(x.n_features);
    const auto count = static_cast<size_t>(x.n_sequences);
    size_t height = 1;
    double* next = nullptr;
    if (x.symbols) {
      symbols.set_size(1, rows);
      std::copy(x.symbols, x.symbols + rows, symbols.begin());
      next = symbols.memptr();
    } else {
      height = features;
      next = const_cast<double*>(x.rows);
    }
    each.reserve(count);
    for (size_t s = 0; s < count; ++s) {
      const auto length = static_cast<size_t>(x.lengths[s]);
      each.emplace_back(next, height, length, false, true);
      next += height * length;
    }
  }
};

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
  require(m.n_mix == 1, "n-mix: expected 1");
}

// What each kind of emission reads from a model's arrays and writes to them.
template <class E>
struct arrays_of;

template <class D>
struct arrays_of<gaussian_emission<D>> {
  static std::vector<gaussian_emission<D>> of_parts(std::vector<D> parts,
                                                    double reg_covar) {
    std::vector<gaussian_emission<D>> made;
    for (D& part : parts)
      made.push_back({std::vector<D>(1, std::move(part)), reg_covar});
    return made;
  }

  static std::vector<gaussian_emission<D>> read(const mlpackrkt_hmm& m,
                                                double reg_covar) {
    const mlpackrkt_gaussians states = {
        nullptr,        m.means,      m.covariances,
        m.n_components, m.n_features, m.emission == MLPACKRKT_HMM_DIAGONAL};
    return of_parts(mlpackrkt::distributions_of<D>(states), reg_covar);
  }

  static void write(const std::vector<gaussian_emission<D>>& emissions,
                    const mlpackrkt_hmm& m) {
    double* mean = m.means;
    double* covariance = m.covariances;
    for (const auto& emission : emissions) {
      const D& part = emission.parts[0];
      require(part.Mean().is_finite() && part.Covariance().is_finite(),
              "reg-covar: the value is too large for the variances of X");
      mean = std::copy(part.Mean().begin(), part.Mean().end(), mean);
      covariance = std::copy(part.Covariance().begin(), part.Covariance().end(),
                             covariance);
    }
  }

  // For states whose rows are known, which replace it.
  static std::vector<gaussian_emission<D>> blank(const mlpackrkt_hmm& m,
                                                 double reg_covar) {
    return of_parts(std::vector<D>(static_cast<size_t>(m.n_components),
                                   D(static_cast<size_t>(m.n_features))),
                    reg_covar);
  }

  // A cluster of a k-means for each state.
  static std::vector<gaussian_emission<D>> start(const mlpackrkt_sequences& x,
                                                 size_t states,
                                                 double reg_covar) {
    const arma::mat& points =
        mlpackrkt::borrow_rows(x.rows, static_cast<size_t>(x.n_rows),
                               static_cast<size_t>(x.n_features))
            .points;
    const mlpackrkt::kmeans_found found = [&] {
      const thread_count team(mlpackrkt::threads_for(points.n_elem * states));
      return mlpackrkt::kmeans_clusters(points, states);
    }();
    return of_parts(
        mlpackrkt::mixture_from_clusters<D>(points, found, reg_covar,
                                            mlpackrkt::kStateTooLittleVariance)
            .parts,
        reg_covar);
  }
};

template <>
struct arrays_of<categorical_emission> {
  static categorical_emission holding(arma::vec shares) {
    // mlpack's constructor from shares would divide them by their sum again.
    categorical_emission made(shares.n_elem);
    made.Probabilities() = std::move(shares);
    return made;
  }

  static std::vector<categorical_emission> read(const mlpackrkt_hmm& m,
                                                double) {
    const auto symbols = static_cast<size_t>(m.n_features);
    std::vector<categorical_emission> made;
    for (int64_t s = 0; s < m.n_components; ++s)
      made.push_back(
          holding(arma::vec(m.emissionprob + s * m.n_features, symbols)));
    return made;
  }

  static void write(const std::vector<categorical_emission>& emissions,
                    const mlpackrkt_hmm& m) {
    double* next = m.emissionprob;
    for (const categorical_emission& emission : emissions)
      next = std::copy(emission.Probabilities().begin(),
                       emission.Probabilities().end(), next);
  }

  static std::vector<categorical_emission> blank(const mlpackrkt_hmm& m,
                                                 double) {
    return std::vector<categorical_emission>(
        static_cast<size_t>(m.n_components),
        categorical_emission(static_cast<size_t>(m.n_features)));
  }

  // mlpack would start every state with the same shares, which no step parts.
  static std::vector<categorical_emission> start(const mlpackrkt_sequences& x,
                                                 size_t states, double) {
    std::vector<categorical_emission> made;
    for (size_t s = 0; s < states; ++s) {
      arma::vec shares(static_cast<size_t>(x.n_features), arma::fill::randu);
      shares /= arma::accu(shares);
      made.push_back(holding(std::move(shares)));
    }
    return made;
  }
};

template <class E>
mlpack::HMM<E> model_with(std::vector<E> emissions) {
  mlpack::HMM<E> made(emissions.size(), emissions[0], 0);
  made.Emission() = std::move(emissions);
  return made;
}

template <class E>
mlpack::HMM<E> model_of(const mlpackrkt_hmm& m, double reg_covar = 0) {
  const auto states = static_cast<size_t>(m.n_components);
  mlpack::HMM<E> made = model_with(arrays_of<E>::read(m, reg_covar));
  made.Initial() = arma::vec(m.startprob, states);
  made.Transition() = arma::mat(m.transmat, states, states);
  return made;
}

// Reads a model as const: the other accessors make it take the logarithms of
// its probabilities again.
template <class E>
void write(const mlpack::HMM<E>& hmm, const mlpackrkt_hmm& m) {
  arma::vec start = hmm.Initial();
  // A row's shares do not add up to 1 where the log densities are large.
  const double sum = arma::accu(start);
  if (std::abs(sum - 1) > 1e-12)
    start /= sum;
  std::copy(start.begin(), start.end(), m.startprob);
  std::copy(hmm.Transition().begin(), hmm.Transition().end(), m.transmat);
  arrays_of<E>::write(hmm.Emission(), m);
}

// The first row whose sequence cannot have come so far, or as many as there
// are.
size_t first_impossible(const arma::vec& log_scales) {
  double sum = 0;
  size_t row = 0;
  while (row < log_scales.n_elem && std::isfinite(sum += log_scales[row]))
    ++row;
  return row;
}

void require_possible(const arma::vec& log_scales, size_t first,
                      const char* model) {
  const size_t row = first_impossible(log_scales);
  require(row == log_scales.n_elem, "X: row " + std::to_string(first + row) +
                                        " is impossible under " + model);
}

template <class E>
arma::vec log_scales_of(const mlpack::HMM<E>& hmm, const arma::mat& x) {
  arma::mat log_shares, forward, backward;
  arma::vec log_scales;
  hmm.LogEstimate(x, log_shares, forward, backward, log_scales);
  return log_scales;
}

template <class E>
double log_likelihood_of(const mlpack::HMM<E>& hmm, const sequences& x) {
  double sum = 0;
  for (const arma::mat& sequence : x.each)
    sum += hmm.LogLikelihood(sequence);
  return sum;
}

template <class E>
void train_on_states(mlpack::HMM<E>& hmm, const sequences& x,
                     const int64_t* states) {
  std::vector<size_t> rows_in(hmm.Emission().size(), 0);
  std::vector<state_path> paths;
  for (const arma::mat& sequence : x.each) {
    state_path path(sequence.n_cols);
    for (size_t& state : path) {
      const int64_t given = *states++;
      require(
          0 <= given && static_cast<size_t>(given) < rows_in.size(),
          "states: expected states of the model, got " + std::to_string(given));
      state = static_cast<size_t>(given);
      ++rows_in[state];
    }
    paths.push_back(path);
  }
  for (size_t state = 0; state < rows_in.size(); ++state)
    require(rows_in[state] > 0,
            "states: no row is in state " + std::to_string(state));
  hmm.Train(x.each, paths);
  // mlpack leaves a state that no row follows with transitions of sum 0.
  arma::mat transitions = std::as_const(hmm).Transition();
  for (size_t from = 0; from < transitions.n_cols; ++from)
    if (arma::accu(transitions.col(from)) == 0)
      transitions.col(from).fill(1 / static_cast<double>(transitions.n_rows));
  hmm.Transition() = transitions;
}

// One call of mlpack's training, of at most `limit` steps. Returns the steps
// and the likelihood that mlpack compared last.
template <class E>
std::pair<size_t, double> take_steps(mlpack::HMM<E>& hmm, const sequences& x,
                                     size_t limit, double tol) {
  training_clock clock{&hmm.Tolerance(), tol, hmm.Emission().size(), limit};
  for (E& emission : hmm.Emission())
    emission.clock = &clock;
  // mlpack compares the first likelihood with 0.
  hmm.Tolerance() = 0;
  const double compared = hmm.Train(x.each);
  for (E& emission : hmm.Emission())
    emission.clock = nullptr;
  return {clock.steps, compared};
}

struct progress {
  size_t steps = 0;
  bool converged = false;
};

template <class E>
progress train(mlpack::HMM<E>& hmm, const sequences& x, size_t most,
               double tol) {
  progress p;
  while (p.steps < most && !p.converged) {
    const auto [steps, compared] = take_steps(hmm, x, most - p.steps, tol);
    p.steps += steps;
    if (p.steps == most)
      break;
    // At its own limit mlpack stops without a comparison.
    p.converged = steps < kMostSteps ||
                  std::abs(log_likelihood_of(hmm, x) - compared) < tol;
  }
  // mlpack compares before a step and hmmlearn after it.
  if (p.converged)
    p.steps += take_steps(hmm, x, 1, 0).first;
  return p;
}

void require_finite_likelihood(double log_likelihood) {
  require(std::isfinite(log_likelihood), "X: the log-likelihood is not finite");
}

template <class E>
void require_possible_start(const mlpack::HMM<E>& hmm, const sequences& x) {
  size_t first = 0;
  double sum = 0;
  for (const arma::mat& sequence : x.each) {
    const arma::vec log_scales = log_scales_of(hmm, sequence);
    require_possible(log_scales, first, "warm-start");
    sum += arma::accu(log_scales);
    first += sequence.n_cols;
  }
  require_finite_likelihood(sum);
}

template <class E>
progress fit(const mlpackrkt_hmm_options& o, const mlpackrkt_sequences& given,
             const int64_t* states, const mlpackrkt_hmm& m) {
  const sequences x(given);
  const auto count = static_cast<size_t>(m.n_components);
  const auto most = static_cast<size_t>(o.n_iter);
  if (o.given) {
    const thread_count alone(1);
    mlpack::HMM<E> hmm = model_of<E>(m, o.reg_covar);
    require_possible_start(hmm, x);
    if (most == 0)
      return {};
    const progress made = train(hmm, x, most, o.tol);
    write(hmm, m);
    return made;
  }
  seed_every_thread(static_cast<size_t>(o.random_state));
  std::vector<E> emissions =
      states ? arrays_of<E>::blank(m, o.reg_covar)
             : arrays_of<E>::start(given, count, o.reg_covar);
  const thread_count alone(1);
  mlpack::HMM<E> hmm = model_with(std::move(emissions));
  progress made;
  if (states) {
    train_on_states(hmm, x, states);
    made.converged = true;
  } else {
    made = train(hmm, x, most, o.tol);
  }
  write(hmm, m);
  return made;
}

struct answers {
  int64_t* states;
  double* path_log_probability;
  double* probabilities;
  double* log_likelihood;
};

template <class E>
void predict(const mlpackrkt_hmm& m, const mlpackrkt_sequences& given,
             const answers& out) {
  const sequences x(given);
  const mlpack::HMM<E> hmm = model_of<E>(m);
  const auto states = static_cast<size_t>(m.n_components);
  constexpr const char* kModel = "the model";
  double log_likelihood = 0, path_log_probability = 0;
  size_t first = 0;
  for (const arma::mat& sequence : x.each) {
    if (out.probabilities) {
      arma::mat log_shares, forward, backward;
      arma::vec log_scales;
      log_likelihood +=
          hmm.LogEstimate(sequence, log_shares, forward, backward, log_scales);
      require_possible(log_scales, first, kModel);
      arma::mat shares(out.probabilities + first * states, states,
                       sequence.n_cols, false, true);
      // mlpack's add up to 1 only where the log densities are not large.
      for (size_t row = 0; row < sequence.n_cols; ++row) {
        const auto log_share = log_shares.col(row);
        shares.col(row) = arma::exp(log_share - log_share.max());
        shares.col(row) /= arma::accu(shares.col(row));
      }
    } else if (out.log_likelihood) {
      log_likelihood += hmm.LogLikelihood(sequence);
    }
    if (out.states || out.path_log_probability) {
      state_path path;
      const double log_probability = hmm.Predict(sequence, path);
      if (!std::isfinite(log_probability))
        require_possible(log_scales_of(hmm, sequence), first, kModel);
      path_log_probability += log_probability;
      if (out.states)
        for (size_t row = 0; row < path.n_elem; ++row)
          out.states[first + row] = static_cast<int64_t>(path[row]);
    }
    first += sequence.n_cols;
  }
  if (out.log_likelihood)
    *out.log_likelihood = log_likelihood;
  if (out.path_log_probability)
    *out.path_log_probability = path_log_probability;
}

// mlpack's draw from shares answers the last of them where their running sum
// rounds to more than 1, however unlikely that one is.
arma::vec below_1(const arma::vec& shares) {
  return shares / arma::accu(shares) *
         (1 - static_cast<double>(shares.n_elem) * kEpsilon);
}

void keep_below_1(categorical_emission& emission) {
  emission.Probabilities() = below_1(emission.Probabilities());
}

template <class D>
void keep_below_1(gaussian_emission<D>&) {}

template <class E>
void sample(const mlpackrkt_hmm& m, size_t count, double* rows,
            int64_t* symbols, int64_t* states) {
  mlpack::HMM<E> hmm = model_of<E>(m);
  for (E& emission : hmm.Emission())
    keep_below_1(emission);
  // mlpack leaves a state unset where the sum of the transitions to it rounds
  // to less than its draw.
  arma::mat transitions = std::as_const(hmm).Transition();
  for (size_t from = 0; from < transitions.n_cols; ++from)
    transitions.col(from) /=
        arma::accu(transitions.col(from)) *
        (1 - 4 * static_cast<double>(transitions.n_rows) * kEpsilon);
  hmm.Transition() = transitions;

  const categorical_emission first = arrays_of<categorical_emission>::holding(
      below_1(std::as_const(hmm).Initial()));
  arma::mat drawn;
  state_path path;
  hmm.Generate(count, drawn, path, static_cast<size_t>(first.Random()[0]));
  for (size_t row = 0; row < count; ++row)
    states[row] = static_cast<int64_t>(path[row]);
  if (symbols)
    for (size_t row = 0; row < count; ++row)
      symbols[row] = static_cast<int64_t>(drawn[row]);
  else
    std::copy(drawn.begin(), drawn.end(), rows);
}

template <class E>
struct type_of {
  using type = E;
};

template <class Body>
auto with_emission(const mlpackrkt_hmm& m, Body&& body) {
  switch (m.emission) {
    case MLPACKRKT_HMM_FULL:
      return body(type_of<gaussian_emission<full>>{});
    case MLPACKRKT_HMM_DIAGONAL:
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
      const progress made = fit<emission>(o, *x, states, *model);
      const thread_count alone(1);
      // Of the model as it was written, as a prediction reads it.
      *log_likelihood =
          log_likelihood_of(model_of<emission>(*model), sequences(*x));
      require_finite_likelihood(*log_likelihood);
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
      predict<typename decltype(kind)::type>(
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
    seed_every_thread(static_cast<size_t>(random_state));
    with_emission(*model, [&](auto kind) {
      sample<typename decltype(kind)::type>(*model, static_cast<size_t>(n),
                                            rows, symbols, states);
    });
  });
}
