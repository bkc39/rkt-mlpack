#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mlpack/core.hpp>
#include <mlpack/methods/naive_bayes.hpp>
#include <string>
#include <vector>

#include "blocks.hpp"
#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::require;

using classifier = mlpack::NaiveBayesClassifier<>;

classifier assembled(const mlpackrkt_gaussian_nb& m) {
  const auto cols = static_cast<size_t>(m.n_features);
  const auto classes = static_cast<size_t>(m.n_classes);
  classifier made(cols, classes, 0.0);
  made.Means() = borrow_rows(m.theta, classes, cols).points;
  made.Variances() = borrow_rows(m.var, classes, cols).points;
  made.Probabilities() = borrow_rows(m.prior, 1, classes).points;
  return made;
}

}  // namespace

int mlpackrkt_gaussian_nb_fit(mlpackrkt_call* call,
                              const mlpackrkt_gaussian_nb_options* options,
                              const double* x, const int64_t* y,
                              double* class_count, double* theta, double* var,
                              double* epsilon) {
  return mlpackrkt::guarded(call, [&] {
    const mlpackrkt_gaussian_nb_options& o = *options;
    require(o.n_classes >= 1, "n-classes: expected at least 1");
    require(o.rows >= 1, "X: expected at least 1 row");
    require(o.cols >= 1, "X: expected at least 1 column");
    const auto cols = static_cast<size_t>(o.cols);
    const auto classes = static_cast<size_t>(o.n_classes);
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(o.rows), cols).points;
    mlpackrkt::require_finite(points, "X");
    const arma::Row<size_t> codes =
        mlpackrkt::codes_of(y, points.n_cols, o.n_classes);
    const classifier trained(points, codes, classes, false, 0.0);

    std::fill(class_count, class_count + classes, 0.0);
    for (const size_t code : codes)
      ++class_count[code];
    arma::mat means(theta, cols, classes, false, true);
    means = trained.Means();
    arma::mat variances(var, cols, classes, false, true);
    variances.zeros();
    for (size_t c = 0; c < classes; ++c) {
      const double n = class_count[c];
      if (n > 1)
        variances.col(c) = trained.Variances().col(c) * (n - 1) / n;
    }
    const arma::vec spread = arma::var(points, 1, 1);
    require(means.is_finite() && variances.is_finite() && spread.is_finite(),
            "X: the values are too large for their squares");
    *epsilon = o.var_smoothing * spread.max();
    require(std::isfinite(*epsilon + variances.max()),
            "var-smoothing: the value is too large for the variances of X");
  });
}

int mlpackrkt_gaussian_nb_predict(mlpackrkt_call* call,
                                  const mlpackrkt_gaussian_nb* model,
                                  const double* x, int64_t rows, int64_t cols,
                                  int64_t* labels, double* probabilities) {
  return mlpackrkt::guarded(call, [&] {
    const mlpackrkt_gaussian_nb& m = *model;
    require(cols == m.n_features, "X: expected " +
                                      std::to_string(m.n_features) +
                                      " columns, got " + std::to_string(cols));
    const auto d = static_cast<size_t>(cols);
    const auto k = static_cast<size_t>(m.n_classes);
    const arma::mat& points =
        borrow_rows(x, static_cast<size_t>(rows), d).points;
    mlpackrkt::require_finite(points, "X");
    const size_t n = points.n_cols;
    const classifier made = assembled(m);

    // mlpack multiplies the rows by a dense matrix with the variances on its
    // diagonal.
    const mlpackrkt::thread_count team(mlpackrkt::threads_for(n * k * d * d));
    constexpr size_t kBlock = 256;
    std::vector<size_t> lost((n + kBlock - 1) / kBlock, n);
    mlpackrkt::for_blocks(n, kBlock, [&](size_t first, size_t last) {
      const size_t count = last - first;
      arma::Row<size_t> likeliest;
      std::vector<double> unasked(probabilities ? 0 : count * k);
      arma::mat shares(
          probabilities ? probabilities + first * k : unasked.data(), k, count,
          false, true);
      made.Classify(borrow_rows(points.colptr(first), count, d).points,
                    likeliest, shares);
      // Where no class has a likelihood, the shares are 0/0.
      for (size_t row = count; row-- > 0;)
        if (std::isnan(shares(0, row)))
          lost[first / kBlock] = first + row;
      if (labels)
        std::copy(likeliest.begin(), likeliest.end(), labels + first);
    });
    for (const size_t row : lost)
      require(row == n,
              "X: row " + std::to_string(row) + " is too far from every class");
  });
}
