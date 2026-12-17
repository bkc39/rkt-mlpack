#include <algorithm>
#include <memory>
#include <mlpack/methods/nystroem_method.hpp>

#include "checks.hpp"
#include "components.hpp"
#include "guarded.hpp"
#include "kernels.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

int mlpackrkt_nystroem_fit(mlpackrkt_call* call, const double* x, int64_t rows,
                           int64_t cols, int64_t n_components,
                           int64_t selection, int64_t random_state,
                           double* components) {
  return mlpackrkt::guarded(call, [&] {
    const auto data = mlpackrkt::borrow_rows(x, rows, cols);
    mlpackrkt::require_decomposable(data.points);
    mlpackrkt::seed_every_thread(random_state);
    arma::mat chosen;
    if (selection == MLPACKRKT_NYSTROEM_KMEANS) {
      // mlpack's k-means adds the threads' sums in the order they finish.
      const mlpackrkt::thread_count alone(1);
      const std::unique_ptr<const arma::mat> centroids(
          mlpack::KMeansSelection<>::Select(data.points, n_components));
      chosen = *centroids;
    } else {
      // mlpack::RandomSelection can draw a row twice.
      chosen = data.points.cols(arma::conv_to<arma::uvec>::from(
          mlpackrkt::random_rows(rows, n_components)));
    }
    std::copy(chosen.begin(), chosen.end(), components);
  });
}

int mlpackrkt_nystroem_transform(mlpackrkt_call* call,
                                 const mlpackrkt_kernel* kernel,
                                 const double* x, int64_t rows, int64_t cols,
                                 const double* components, int64_t n_components,
                                 double* out) {
  return mlpackrkt::guarded(call, [&] {
    const auto data = mlpackrkt::borrow_rows(x, rows, cols);
    mlpackrkt::require_decomposable(data.points);
    const auto chosen = mlpackrkt::borrow_rows(components, n_components, cols);

    // The features turn with the singular vectors of the components' kernel,
    // which rounding can change. On one thread every call finds the same ones.
    const mlpackrkt::thread_count alone(1);
    arma::mat features;
    mlpackrkt::with_kernel(
        *kernel, arma::join_rows(chosen.points, data.points),
        [&](auto kernel, const arma::mat& points) {
          mlpack::NystroemMethod<decltype(kernel), mlpack::OrderedSelection>(
              points, kernel, n_components)
              .Apply(features);
        });
    mlpackrkt::require(features.is_finite(), "the decomposition failed");
    const arma::mat wanted = features.tail_rows(rows).t();
    std::copy(wanted.begin(), wanted.end(), out);
  });
}
