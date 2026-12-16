#include <algorithm>
#include <mlpack/core/data/scaler_methods/max_abs_scaler.hpp>
#include <mlpack/core/data/scaler_methods/min_max_scaler.hpp>
#include <mlpack/core/data/scaler_methods/standard_scaler.hpp>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::require;

void write(const arma::vec& values, double* out) {
  std::copy(values.begin(), values.end(), out);
}

template <class Scaler>
Scaler fitted(Scaler scaler, const double* x, int64_t rows, int64_t cols) {
  const auto data = borrow_rows(x, rows, cols);
  mlpackrkt::require_finite(data.points, "X");
  scaler.Fit(data.points);
  return scaler;
}

// Copies X to `out` and calls change(columns) on the copy.
template <class Change>
void change_columns(const double* x, int64_t rows, int64_t cols, double* out,
                    Change&& change) {
  const auto data = borrow_rows(x, rows, cols);
  mlpackrkt::require_finite(data.points, "X");
  arma::mat changed(out, cols, rows, false, true);
  changed = data.points;
  change(changed);
  require(changed.is_finite(), "X: the scaled values are not finite");
}

arma::vec borrow(const double* values, int64_t size) {
  return arma::vec(const_cast<double*>(values), size, false, true);
}

}  // namespace

int mlpackrkt_standard_scaler_fit(mlpackrkt_call* call, const double* x,
                                  int64_t rows, int64_t cols, double* mean,
                                  double* scale) {
  return mlpackrkt::guarded(call, [&] {
    const auto scaler = fitted(mlpack::StandardScaler(), x, rows, cols);
    write(scaler.ItemMean(), mean);
    if (!scale)
      return;
    require(scaler.ItemStdDev().is_finite(),
            "X: the values are too large for their squares");
    write(scaler.ItemStdDev(), scale);
  });
}

int mlpackrkt_min_max_scaler_fit(mlpackrkt_call* call, const double* x,
                                 int64_t rows, int64_t cols, double low,
                                 double high, double* data_min,
                                 double* data_max, double* scale, double* min) {
  return mlpackrkt::guarded(call, [&] {
    const auto scaler = fitted(mlpack::MinMaxScaler(low, high), x, rows, cols);
    // mlpack gives a range that overflows a scale of 0.
    require(scaler.Scale().is_finite() && arma::all(scaler.Scale() > 0),
            "X: a column's range is too large or too small for feature-range");
    write(scaler.ItemMin(), data_min);
    write(scaler.ItemMax(), data_max);
    write(scaler.Scale(), scale);
    write(low - scaler.ItemMin() % scaler.Scale(), min);
  });
}

int mlpackrkt_max_abs_scaler_fit(mlpackrkt_call* call, const double* x,
                                 int64_t rows, int64_t cols, double* scale) {
  return mlpackrkt::guarded(call, [&] {
    write(fitted(mlpack::MaxAbsScaler(), x, rows, cols).Scale(), scale);
  });
}

int mlpackrkt_multiply_add(mlpackrkt_call* call, const double* x, int64_t rows,
                           int64_t cols, const double* factor,
                           const double* term, double* out) {
  return mlpackrkt::guarded(call, [&] {
    change_columns(x, rows, cols, out, [&](arma::mat& changed) {
      if (factor)
        changed.each_col() %= borrow(factor, cols);
      if (term)
        changed.each_col() += borrow(term, cols);
    });
  });
}

int mlpackrkt_subtract_divide(mlpackrkt_call* call, const double* x,
                              int64_t rows, int64_t cols, const double* term,
                              const double* divisor, double* out) {
  return mlpackrkt::guarded(call, [&] {
    change_columns(x, rows, cols, out, [&](arma::mat& changed) {
      if (term)
        changed.each_col() -= borrow(term, cols);
      if (divisor)
        changed.each_col() /= borrow(divisor, cols);
    });
  });
}
