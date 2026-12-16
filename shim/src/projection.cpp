#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

using mlpackrkt::borrow_rows;

int mlpackrkt_project(mlpackrkt_call* call, const double* x, int64_t rows,
                      int64_t cols, const double* components,
                      int64_t n_components, const double* mean, double* out) {
  return mlpackrkt::guarded(call, [&] {
    const auto data = borrow_rows(x, rows, cols);
    const auto directions = borrow_rows(components, n_components, cols);
    mlpackrkt::require_finite(data.points, "X");
    arma::mat projected(out, n_components, rows, false, true);
    if (mean) {
      const auto origin = borrow_rows(mean, 1, cols);
      const arma::mat centred = data.points.each_col() - origin.points.col(0);
      projected = directions.points.t() * centred;
    } else {
      projected = directions.points.t() * data.points;
    }
    mlpackrkt::require(projected.is_finite(), "X: its scores are not finite");
  });
}

int mlpackrkt_reconstruct(mlpackrkt_call* call, const double* x, int64_t rows,
                          int64_t n_components, const double* components,
                          int64_t cols, const double* mean, double* out) {
  return mlpackrkt::guarded(call, [&] {
    const auto projected = borrow_rows(x, rows, n_components);
    const auto directions = borrow_rows(components, n_components, cols);
    mlpackrkt::require_finite(projected.points, "X");
    arma::mat restored(out, cols, rows, false, true);
    restored = directions.points * projected.points;
    if (mean)
      restored.each_col() += borrow_rows(mean, 1, cols).points.col(0);
    mlpackrkt::require(restored.is_finite(),
                       "X: the restored rows are not finite");
  });
}
