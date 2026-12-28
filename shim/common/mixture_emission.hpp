#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <string>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "emissions.hpp"
#include "gaussian_em.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "hmm_arrays.hpp"
#include "hmm_passes.hpp"
#include "kmeans.hpp"
#include "mlpackrkt.h"
#include "shares.hpp"

namespace mlpackrkt {

// What a state of mlpack::HMM gives: rows of a mixture. mlpack's own mixture
// would start again from a k-means at every step, which can lower the
// likelihood: this one goes on from the mixture it has.
template <class D>
struct mixture_emission {
  mixture<D> model;
  double reg_covar = 0;
  training_clock* clock = nullptr;
  // Of the fit to a known state's rows alone, and how it ended.
  mlpackrkt_gaussian_mixture_options options{};
  progress ended{};

  size_t Dimensionality() const {
    return model.parts[0].Dimensionality();
  }

  double LogProbability(const arma::vec& x) const {
    arma::vec joint = arma::log(model.weights);
    for (size_t c = 0; c < joint.n_elem; ++c)
      joint[c] += model.parts[c].LogProbability(x);
    return mlpack::AccuLog(joint);
  }

  void LogProbability(const arma::mat& x, arma::vec& densities) const {
    arma::mat joint(x.n_cols, model.parts.size());
    for (size_t c = 0; c < joint.n_cols; ++c) {
      arma::vec part = joint.unsafe_col(c);
      model.parts[c].LogProbability(x, part);
      part += std::log(model.weights[c]);
    }
    mlpack::LogSumExp(joint, densities);
  }

  // Once keep_below_1 has scaled the weights.
  arma::vec Random() const {
    mlpack::DiscreteDistribution<> pick(model.weights.n_elem);
    pick.Probabilities() = model.weights;
    return model.parts[static_cast<size_t>(pick.Random()[0])].Random();
  }

  // With known states: x holds this state's rows.
  void Train(const arma::mat& x) {
    const auto k = static_cast<size_t>(options.n_components);
    require(x.n_cols >= k, "states: expected at least " + std::to_string(k) +
                               " rows in each state");
    options.rows = static_cast<int64_t>(x.n_cols);
    arma::vec weights(k);
    arma::mat means(x.n_rows, k), covariances(cells(x.n_rows), k);
    auto found = fit_mixture<D>(
        x, options, {weights.memptr(), means.memptr(), covariances.memptr()});
    model = std::move(found.model);
    ended = {static_cast<size_t>(found.steps), found.converged};
  }

  // mlpack's step would make the weights of a state that no row is in NaN.
  void Train(const arma::mat& x, const arma::vec& shares) {
    if (arma::accu(shares) > 0) {
      em_step(x, shares, model.parts, model.weights, regularised(reg_covar));
      add_up_to_1(model.weights);
    }
    if (clock)
      clock->tick();
  }

  static size_t cells(size_t cols) {
    return std::is_same_v<D, diagonal> ? cols : cols * cols;
  }
};

template <class D>
void keep_below_1(mixture_emission<D>& emission) {
  emission.model.weights = below_1(emission.model.weights);
}

template <class D>
progress steps_of(const std::vector<mixture_emission<D>>& emissions) {
  progress all{0, true};
  for (const auto& emission : emissions) {
    all.steps = std::max(all.steps, emission.ended.steps);
    all.converged = all.converged && emission.ended.converged;
  }
  return all;
}

// A cluster of fewer rows than k gives one component for each, and one if it
// has none. The others have weight 0 and the mean and spread of the whole.
template <class D>
mixture<D> mixture_of_cluster(const arma::mat& members, const arma::vec& centre,
                              size_t k, double reg_covar) {
  if (members.n_cols >= k)
    return mixture_from_clusters<D>(members, clusters_of(members, k),
                                    reg_covar);
  const kmeans_found one{std::vector<size_t>(members.n_cols, 0), centre};
  const D whole = mixture_from_clusters<D>(members, one, reg_covar).parts[0];
  mixture<D> made{arma::vec(1, arma::fill::ones), {whole}};
  if (members.n_cols > 0)
    made = mixture_from_clusters<D>(
        members, clusters_of(members, members.n_cols), reg_covar);
  made.weights.resize(k);
  made.parts.resize(k, whole);
  return made;
}

template <class D>
struct arrays_of<mixture_emission<D>> {
  using emissions = std::vector<mixture_emission<D>>;

  static mixture_arrays at(const mlpackrkt_hmm& m, int64_t state) {
    const int64_t first = state * m.n_mix;
    const auto cells = static_cast<int64_t>(
        mixture_emission<D>::cells(static_cast<size_t>(m.n_features)));
    return {m.weights + first, m.means + first * m.n_features,
            m.covariances + first * cells};
  }

  static emissions read(const mlpackrkt_hmm& m, double reg_covar) {
    emissions made;
    for (int64_t s = 0; s < m.n_components; ++s) {
      const mixture_arrays arrays = at(m, s);
      const mlpackrkt_gaussians state = {
          arrays.weights, arrays.means, arrays.covariances,
          m.n_mix,        m.n_features, m.emission == MLPACKRKT_HMM_DIAGONAL};
      made.push_back({{arma::vec(arrays.weights, static_cast<size_t>(m.n_mix)),
                       distributions_of<D>(state)},
                      reg_covar});
    }
    return made;
  }

  static void write(const emissions& states, const mlpackrkt_hmm& m) {
    for (size_t s = 0; s < states.size(); ++s)
      write_mixture(states[s].model, at(m, static_cast<int64_t>(s)));
  }

  static emissions blank(const mlpackrkt_hmm& m,
                         const mlpackrkt_hmm_options& o) {
    mixture_emission<D> state;
    state.model.parts.emplace_back(static_cast<size_t>(m.n_features));
    state.options = {0,          m.n_features,
                     m.n_mix,    m.emission == MLPACKRKT_HMM_DIAGONAL,
                     o.n_iter,   o.random_state,
                     0,          o.tol,
                     o.reg_covar};
    return emissions(static_cast<size_t>(m.n_components), state);
  }

  static emissions start(const mlpackrkt_sequences& x, const mlpackrkt_hmm& m,
                         double reg_covar) {
    const arma::mat& points = borrow_rows(x.rows, static_cast<size_t>(x.n_rows),
                                          static_cast<size_t>(x.n_features))
                                  .points;
    const kmeans_found found =
        clusters_of(points, static_cast<size_t>(m.n_components));
    const arma::uvec labels = arma::conv_to<arma::uvec>::from(found.labels);
    const thread_count alone(1);
    emissions made;
    for (size_t s = 0; s < found.centres.n_cols; ++s)
      made.push_back(
          {mixture_of_cluster<D>(points.cols(arma::find(labels == s)),
                                 found.centres.col(s),
                                 static_cast<size_t>(m.n_mix), reg_covar),
           reg_covar});
    return made;
  }
};

}  // namespace mlpackrkt
