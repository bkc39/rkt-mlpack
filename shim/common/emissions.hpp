#pragma once

#include <cstddef>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/gmm.hpp>
#include <vector>

#include "checks.hpp"
#include "gaussians.hpp"
#include "kmeans.hpp"

namespace mlpackrkt {

constexpr const char* kStateTooLittleVariance =
    "X: a state has too little variance, even with reg-covar";

// Ends mlpack::HMM's training after a step of our choice. HMM has a fixed limit
// of 1,000 steps and does not count them, but it trains every state once in
// each and compares the likelihood with its tolerance before the next, so the
// last state trained in a step can set what that comparison finds.
struct training_clock {
  double* tolerance;
  double tol;
  size_t states, limit, calls = 0, steps = 0;

  void tick() {
    if (++calls % states != 0)
      return;
    // A likelihood that is not finite is within no tolerance.
    require(++steps <= limit, "X: the log-likelihood is not finite");
    *tolerance = steps == limit ? std::numeric_limits<double>::infinity() : tol;
  }
};

// One step of mlpack's EM for a mixture, on rows that count by their shares.
template <class D>
void em_step(const arma::mat& x, const arma::vec& shares, std::vector<D>& parts,
             arma::vec& weights, const regularised& policy) {
  mlpack::EMFit<mlpack::KMeans<>, regularised, D> em(2, 0, mlpack::KMeans<>(),
                                                     policy);
  em.Estimate(x, shares, parts, weights, true);
}

// What a state of mlpack::HMM gives: rows of one Gaussian. mlpack's own Train
// for a Gaussian divides by other numbers than the state's share of the rows,
// and caps a full covariance's condition number, so each step is one of its EM
// for a mixture, of one part.
template <class D>
struct gaussian_emission {
  std::vector<D> parts;
  double reg_covar = 0;
  training_clock* clock = nullptr;

  size_t Dimensionality() const {
    return parts[0].Dimensionality();
  }

  double LogProbability(const arma::vec& x) const {
    return parts[0].LogProbability(x);
  }

  void LogProbability(const arma::mat& x, arma::vec& densities) const {
    parts[0].LogProbability(x, densities);
  }

  arma::vec Random() const {
    return parts[0].Random();
  }

  // With known states: x holds this state's rows.
  void Train(const arma::mat& x) {
    const kmeans_found all{std::vector<size_t>(x.n_cols, 0),
                           arma::mat(x.n_rows, 1, arma::fill::zeros)};
    parts = mixture_from_clusters<D>(x, all, reg_covar, kStateTooLittleVariance)
                .parts;
    step(x, arma::vec(x.n_cols, arma::fill::ones));
  }

  void Train(const arma::mat& x, const arma::vec& shares) {
    step(x, shares);
    if (clock)
      clock->tick();
  }

 private:
  void step(const arma::mat& x, const arma::vec& shares) {
    arma::vec weights(1, arma::fill::ones);
    em_step(x, shares, parts, weights,
            regularised(reg_covar, kStateTooLittleVariance));
  }
};

struct categorical_emission : mlpack::DiscreteDistribution<> {
  using mlpack::DiscreteDistribution<>::DiscreteDistribution;

  training_clock* clock = nullptr;

  void Train(const arma::mat& x) {
    mlpack::DiscreteDistribution<>::Train(x);
  }

  void Train(const arma::mat& x, const arma::vec& shares) {
    mlpack::DiscreteDistribution<>::Train(x, shares);
    if (clock)
      clock->tick();
  }
};

}  // namespace mlpackrkt
