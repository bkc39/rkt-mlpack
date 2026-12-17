#include <algorithm>
#include <mlpack/methods/pca.hpp>

#include "checks.hpp"
#include "components.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

int mlpackrkt_pca_fit(mlpackrkt_call* call, const double* x, int64_t rows,
                      int64_t cols, double* components,
                      double* explained_variance, double* mean) {
  return mlpackrkt::guarded(call, [&] {
    const auto data = mlpackrkt::borrow_rows(x, rows, cols);
    mlpackrkt::require_decomposable(data.points);
    mlpackrkt::require(rows > 1, "X: expected at least 2 rows");
    mlpackrkt::require_different_rows(data.points);

    arma::mat projected, directions;
    arma::vec variance;
    mlpack::PCA<>().Apply(data.points, projected, variance, directions);

    const size_t kept = std::min(rows, cols);
    mlpackrkt::require(variance.n_elem == kept, "the decomposition failed");
    mlpackrkt::require(arma::accu(variance) > 0,
                       "X: the values vary too little for their squares");
    directions.resize(cols, kept);
    mlpackrkt::fix_signs(directions);
    const arma::vec means = arma::mean(data.points, 1);
    std::copy(directions.begin(), directions.end(), components);
    std::copy(variance.begin(), variance.end(), explained_variance);
    std::copy(means.begin(), means.end(), mean);
  });
}
