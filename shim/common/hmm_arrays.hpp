#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <mlpack/methods/hmm.hpp>
#include <utility>
#include <vector>

#include "checks.hpp"
#include "emissions.hpp"
#include "gaussians.hpp"
#include "guarded.hpp"
#include "kmeans.hpp"
#include "mlpackrkt.h"
#include "shares.hpp"

namespace mlpackrkt {

template <class E>
struct arrays_of;

// The caller seeds.
inline kmeans_found clusters_of(const arma::mat& points, size_t clusters) {
  const thread_count team(threads_for(points.n_elem * clusters));
  return kmeans_clusters(points, clusters);
}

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
    return of_parts(distributions_of<D>(states), reg_covar);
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
  static std::vector<gaussian_emission<D>> blank(
      const mlpackrkt_hmm& m, const mlpackrkt_hmm_options& o) {
    return of_parts(std::vector<D>(static_cast<size_t>(m.n_components),
                                   D(static_cast<size_t>(m.n_features))),
                    o.reg_covar);
  }

  static std::vector<gaussian_emission<D>> start(const mlpackrkt_sequences& x,
                                                 const mlpackrkt_hmm& m,
                                                 double reg_covar) {
    const arma::mat& points = borrow_rows(x.rows, static_cast<size_t>(x.n_rows),
                                          static_cast<size_t>(x.n_features))
                                  .points;
    const kmeans_found found =
        clusters_of(points, static_cast<size_t>(m.n_components));
    const thread_count alone(1);
    return of_parts(mixture_from_clusters<D>(points, found, reg_covar,
                                             kStateTooLittleVariance)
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
                                                 const mlpackrkt_hmm_options&) {
    return std::vector<categorical_emission>(
        static_cast<size_t>(m.n_components),
        categorical_emission(static_cast<size_t>(m.n_features)));
  }

  // mlpack would start every state with the same shares, which no step parts.
  static std::vector<categorical_emission> start(const mlpackrkt_sequences& x,
                                                 const mlpackrkt_hmm& m,
                                                 double) {
    std::vector<categorical_emission> made;
    for (int64_t s = 0; s < m.n_components; ++s) {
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
void write_model(const mlpack::HMM<E>& hmm, const mlpackrkt_hmm& m) {
  arma::vec start = hmm.Initial();
  add_up_to_1(start);
  std::copy(start.begin(), start.end(), m.startprob);
  arma::mat transitions = hmm.Transition();
  transitions.each_col([](arma::vec& leaving) { add_up_to_1(leaving); });
  std::copy(transitions.begin(), transitions.end(), m.transmat);
  arrays_of<E>::write(hmm.Emission(), m);
}

}  // namespace mlpackrkt
