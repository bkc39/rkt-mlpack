#include <algorithm>
#include <mlpack/methods/radical.hpp>

#include "checks.hpp"
#include "components.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

int mlpackrkt_radical_fit(mlpackrkt_call* call,
                          const mlpackrkt_radical_options* options,
                          const double* x, double* components, double* mixing,
                          double* mean) {
  return mlpackrkt::guarded(call, [&] {
    const auto data = mlpackrkt::borrow_rows(x, options->rows, options->cols);
    mlpackrkt::require_decomposable(data.points);
    const arma::vec means = arma::mean(data.points, 1);
    const arma::mat centred = data.points.each_col() - means;
    // mlpack divides by the square roots of the covariance's singular values.
    const arma::mat products = centred * centred.t();
    mlpackrkt::require(
        arma::rank(products) == products.n_rows,
        "X: the columns must be linearly independent and of similar scale");

    mlpackrkt::seed_every_thread(options->random_state);
    arma::mat sources, whitening;
    mlpack::util::Timers timers;
    mlpack::Radical(options->noise_std_dev, options->replicates,
                    options->angles, options->sweeps)
        .Apply(centred, sources, whitening, timers);

    // mlpack rotates the sources but not the matrix that it returns with them.
    arma::mat unmixing = arma::solve(centred.t(), sources.t());
    mlpackrkt::fix_signs(unmixing);
    const arma::mat inverse = arma::inv(unmixing);
    std::copy(unmixing.begin(), unmixing.end(), components);
    std::copy(inverse.begin(), inverse.end(), mixing);
    std::copy(means.begin(), means.end(), mean);
  });
}
