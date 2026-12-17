#include <algorithm>
#include <mlpack/methods/randomized_svd.hpp>

#include "checks.hpp"
#include "components.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

int mlpackrkt_tsvd_fit(mlpackrkt_call* call,
                       const mlpackrkt_tsvd_options* options, const double* x,
                       double* components, double* singular_values,
                       double* explained_variance,
                       double* explained_variance_ratio) {
  return mlpackrkt::guarded(call, [&] {
    const size_t rows = options->rows, cols = options->cols;
    const size_t kept = options->n_components;
    const auto data = mlpackrkt::borrow_rows(x, rows, cols);
    mlpackrkt::require_decomposable(data.points);

    const size_t drawn =
        std::min<size_t>({kept + options->n_oversamples, rows, cols});
    mlpackrkt::seed_every_thread(options->random_state);
    arma::mat directions, v;
    arma::vec singular;
    // Given no mean, mlpack subtracts the data's own.
    const arma::mat no_mean(cols, 1, arma::fill::zeros);
    mlpack::RandomizedSVD(drawn, options->n_iter)
        .Apply(data.points, directions, singular, v, kept, no_mean);

    mlpackrkt::require(singular.n_elem >= kept, "the decomposition failed");
    directions.resize(cols, kept);
    mlpackrkt::fix_signs(directions);
    const arma::mat scores = directions.t() * data.points;
    const arma::vec variance = arma::var(scores, 1, 1);
    const double total = arma::accu(arma::var(data.points, 1, 1));
    const arma::vec ratio = variance / (total > 0 ? total : 1);
    std::copy(directions.begin(), directions.end(), components);
    std::copy_n(singular.begin(), kept, singular_values);
    std::copy(variance.begin(), variance.end(), explained_variance);
    std::copy(ratio.begin(), ratio.end(), explained_variance_ratio);
  });
}
