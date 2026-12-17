#include <algorithm>
#include <mlpack/methods/kernel_pca.hpp>

#include "checks.hpp"
#include "components.hpp"
#include "guarded.hpp"
#include "kernels.hpp"
#include "mlpackrkt.h"

int mlpackrkt_kernel_pca_fit(mlpackrkt_call* call,
                             const mlpackrkt_kernel_pca_options* options,
                             const double* x, double* eigenvalues,
                             double* eigenvectors, double* scores) {
  return mlpackrkt::guarded(call, [&] {
    const size_t rows = options->rows, kept = options->n_components;
    const auto data = mlpackrkt::borrow_rows(x, rows, options->cols);
    mlpackrkt::require_decomposable(data.points);
    mlpackrkt::require_different_rows(data.points);

    arma::mat projected, vectors;
    arma::vec values;
    mlpackrkt::with_kernel(options->kernel, data.points,
                           [&](auto kernel, const arma::mat& points) {
                             mlpack::KernelPCA<decltype(kernel)>(kernel).Apply(
                                 points, projected, values, vectors, kept);
                           });

    vectors.resize(rows, kept);
    arma::mat coordinates = projected.head_rows(kept).t();
    // mlpack divides by the square roots of the eigenvalues, and those of the
    // directions in which the rows do not vary are 0 but for rounding.
    for (size_t i = 0; i < kept; ++i) {
      if (values(i) > 1e-12 * values(0))
        continue;
      values(i) = 0;
      coordinates.col(i).zeros();
    }
    mlpackrkt::fix_signs(vectors, &coordinates);
    arma::inplace_trans(vectors);
    arma::inplace_trans(coordinates);
    std::copy_n(values.begin(), kept, eigenvalues);
    std::copy(vectors.begin(), vectors.end(), eigenvectors);
    std::copy(coordinates.begin(), coordinates.end(), scores);
  });
}
