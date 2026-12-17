#include <algorithm>
#include <cmath>
#include <limits>
#include <mlpack/methods/amf.hpp>
#include <sstream>
#include <stdexcept>

#include "checks.hpp"
#include "components.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

void require_nonnegative(const arma::mat& values, const char* name) {
  mlpackrkt::require_finite(values, name);
  if (values.min() >= 0)
    return;
  const arma::uvec first = arma::find(values < 0, 1);
  std::ostringstream message;
  message << name << ": expected no negative values, got " << values(first(0))
          << " at row " << first(0) / values.n_rows << ", column "
          << first(0) % values.n_rows;
  throw std::invalid_argument(message.str());
}

double distance(const arma::mat& data, const arma::mat& fitted) {
  return arma::norm(data - fitted, "fro");
}

// scikit-learn's reconstruction_err_ for this loss.
double divergence(const arma::mat& data, const arma::mat& fitted) {
  const double least = std::numeric_limits<float>::epsilon();
  double sum = 0;
  for (size_t i = 0; i < data.n_elem; ++i) {
    sum += fitted[i] - data[i];
    if (data[i] > least)
      sum += data[i] * std::log(data[i] / std::max(fitted[i], least));
  }
  return std::sqrt(2 * std::max(sum, 0.0));
}

using loss_function = double (*)(const arma::mat&, const arma::mat&);

// scikit-learn's rule: stop when ten iterations lower the loss by less than
// `tol` times the loss of the start. mlpack's own rule compares the sizes of
// W * H, which can stand still long before the loss does.
class loss_termination {
 public:
  loss_termination(loss_function loss, double tol, size_t max_iter)
      : loss_(loss), tol_(tol), max_iter_(max_iter) {}

  void Initialize(const arma::mat& data) {
    data_ = &data;
  }

  // mlpack asks before every iteration.
  bool IsConverged(const arma::mat& basis, const arma::mat& weights) {
    done_ = asked_++;
    if (done_ == max_iter_)
      return true;
    if (tol_ == 0 || done_ % 10 != 0)
      return false;
    const double before = now_;
    now_ = loss_(*data_, basis * weights);
    if (done_ > 0)
      return before - now_ < tol_ * start_;
    start_ = now_;
    return false;
  }

  const double& Index() const {
    return now_;
  }
  const size_t& Iteration() const {
    return done_;
  }

 private:
  loss_function loss_;
  double tol_;
  size_t max_iter_;
  const arma::mat* data_ = nullptr;
  size_t asked_ = 0, done_ = 0;
  double start_ = 0, now_ = 0;
};

template <class Update>
int64_t factorize(const arma::mat& data, loss_function loss,
                  const mlpackrkt_nmf_options& options, arma::mat& basis,
                  arma::mat& weights) {
  mlpack::AMF<loss_termination, mlpack::NoInitialization, Update> amf(
      loss_termination(loss, options.tol, options.max_iter));
  amf.Apply(data, options.n_components, basis, weights);
  return amf.TerminationPolicy().Iteration();
}

}  // namespace

int mlpackrkt_nmf_fit(mlpackrkt_call* call,
                      const mlpackrkt_nmf_options* options, const double* x,
                      double* components, double* scores, int64_t* n_iter,
                      double* reconstruction_err) {
  return mlpackrkt::guarded(call, [&] {
    const size_t rows = options->rows, cols = options->cols;
    const size_t kept = options->n_components;
    const auto data = mlpackrkt::borrow_rows(x, rows, cols);
    mlpackrkt::require_decomposable(data.points);
    require_nonnegative(data.points, "X");

    // mlpack adds 1e-15 to what it divides by, which is not small beside small
    // data. A power of two brings the mean near 1 without rounding.
    const double mean = arma::accu(data.points) / data.points.n_elem;
    const double unit =
        mean > 0 ? std::exp2(std::floor(std::ilogb(mean) / 2.0)) : 1;
    const arma::mat scaled = data.points / unit / unit;

    arma::mat basis(components, cols, kept), weights(scores, kept, rows);
    if (options->init == MLPACKRKT_NMF_INIT_GIVEN) {
      require_nonnegative(basis, "init: components");
      require_nonnegative(weights, "init: scores");
      basis /= unit;
      weights /= unit;
    } else {
      mlpackrkt::seed_every_thread(options->random_state);
      // Not mlpack's default, an average of five rows: where all five are 0,
      // the multiplicative updates keep the component at 0.
      mlpack::RandomAMFInitialization::Initialize(scaled, kept, basis, weights);
      const double size = std::sqrt(mean / unit / unit / kept);
      basis *= size;
      weights *= size;
    }

    const bool frobenius = options->update != MLPACKRKT_NMF_MU_DIVERGENCE;
    const loss_function loss = frobenius ? distance : divergence;
    if (options->update == MLPACKRKT_NMF_ALS)
      *n_iter = factorize<mlpack::NMFALSUpdate>(scaled, loss, *options, basis,
                                                weights);
    else if (frobenius)
      *n_iter = factorize<mlpack::NMFMultiplicativeDistanceUpdate>(
          scaled, loss, *options, basis, weights);
    else
      *n_iter = factorize<mlpack::NMFMultiplicativeDivergenceUpdate>(
          scaled, loss, *options, basis, weights);

    mlpackrkt::require(basis.is_finite() && weights.is_finite(),
                       "the factorization failed");
    *reconstruction_err =
        loss(scaled, basis * weights) * unit * (frobenius ? unit : 1);
    basis *= unit;
    weights *= unit;
    std::copy(basis.begin(), basis.end(), components);
    std::copy(weights.begin(), weights.end(), scores);
  });
}
