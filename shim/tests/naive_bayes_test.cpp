#include <gtest/gtest.h>
#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/naive_bayes.hpp>
#include <random>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;
using codes = std::vector<int64_t>;

struct fitted {
  int status = -1;
  std::string message;
  values class_count, theta, var;
  double epsilon = -1;
};

struct predicted {
  int status = -1;
  std::string message;
  codes labels;
  values probabilities;
};

fitted fit(const values& x, int64_t cols, const codes& y, int64_t classes,
           double var_smoothing = 1e-9) {
  const auto k = static_cast<size_t>(classes);
  const auto cells = k * static_cast<size_t>(cols);
  const mlpackrkt_gaussian_nb_options options = {static_cast<int64_t>(y.size()),
                                                 cols, classes, var_smoothing};
  fitted out;
  out.class_count.assign(k, -1);
  out.theta.assign(cells, -1);
  out.var.assign(cells, -1);
  mlpackrkt_call call = {1, {}};
  out.status = mlpackrkt_gaussian_nb_fit(
      &call, &options, x.data(), y.data(), out.class_count.data(),
      out.theta.data(), out.var.data(), &out.epsilon);
  out.message = call.message;
  return out;
}

enum class asked { both, labels, probabilities };

predicted predict(const values& theta, const values& var, const values& prior,
                  const values& x, int64_t cols, int64_t threads = 1,
                  asked wanted = asked::both) {
  const auto k = static_cast<int64_t>(prior.size());
  const auto width = static_cast<int64_t>(theta.size()) / k;
  const auto rows = static_cast<int64_t>(x.size()) / cols;
  const mlpackrkt_gaussian_nb model = {theta.data(), var.data(), prior.data(),
                                       k, width};
  predicted out;
  if (wanted != asked::probabilities)
    out.labels.assign(static_cast<size_t>(rows), -1);
  if (wanted != asked::labels)
    out.probabilities.assign(static_cast<size_t>(rows * k), -1);
  mlpackrkt_call call = {threads, {}};
  out.status = mlpackrkt_gaussian_nb_predict(
      &call, &model, x.data(), rows, cols,
      wanted == asked::probabilities ? nullptr : out.labels.data(),
      wanted == asked::labels ? nullptr : out.probabilities.data());
  out.message = call.message;
  return out;
}

constexpr int64_t kCols = 5, kClasses = 3;

struct sample {
  values x;
  codes y;
};

sample draw(size_t rows) {
  std::mt19937 generator(1);
  std::uniform_real_distribution<> uniform;
  sample out;
  for (size_t row = 0; row < rows; ++row) {
    out.y.push_back(static_cast<int64_t>(row % kClasses));
    for (int64_t col = 0; col < kCols; ++col)
      out.x.push_back(uniform(generator) * static_cast<double>(col + 1) +
                      0.2 * static_cast<double>(out.y.back()));
  }
  return out;
}

arma::mat as_points(const values& x) {
  return arma::mat(x.data(), kCols, x.size() / kCols);
}

mlpack::NaiveBayesClassifier<> trained(const sample& s) {
  arma::Row<size_t> labels(s.y.size());
  std::copy(s.y.begin(), s.y.end(), labels.begin());
  return mlpack::NaiveBayesClassifier<>(as_points(s.x), labels, kClasses, false,
                                        0.0);
}

values to_values(const arma::mat& m) {
  return values(m.begin(), m.end());
}

TEST(NaiveBayes, FitsMlpacksMeansAndItsVariancesOverTheCount) {
  const sample s = draw(100);
  const fitted got = fit(s.x, kCols, s.y, kClasses);
  ASSERT_EQ(got.status, 0) << got.message;
  const mlpack::NaiveBayesClassifier<> direct = trained(s);
  EXPECT_EQ(got.class_count, (values{34, 33, 33}));
  EXPECT_EQ(got.theta, to_values(direct.Means()));
  for (size_t c = 0; c < kClasses; ++c) {
    const double n = got.class_count[c];
    for (size_t col = 0; col < kCols; ++col) {
      const double want = direct.Variances()(col, c) * ((n - 1) / n);
      EXPECT_NEAR(got.var[c * kCols + col], want, 1e-15 * want);
    }
  }
}

TEST(NaiveBayes, EpsilonIsAShareOfTheLargestVarianceOfAColumn) {
  const sample s = draw(100);
  double largest = 0;
  for (size_t col = 0; col < kCols; ++col) {
    double mean = 0, spread = 0;
    for (size_t row = 0; row < s.y.size(); ++row)
      mean += s.x[row * kCols + col] / 100;
    for (size_t row = 0; row < s.y.size(); ++row)
      spread += std::pow(s.x[row * kCols + col] - mean, 2) / 100;
    largest = std::max(largest, spread);
  }
  for (const double share : {0.0, 1e-9, 0.25}) {
    const fitted got = fit(s.x, kCols, s.y, kClasses, share);
    ASSERT_EQ(got.status, 0) << got.message;
    EXPECT_NEAR(got.epsilon, share * largest, 1e-12 * share * largest);
  }
}

const values kPrior = {0.5, 0.25, 0.25};

TEST(NaiveBayes, PredictsWhatMlpackDoesAcrossABlock) {
  const sample s = draw(600);
  const fitted f = fit(s.x, kCols, s.y, kClasses);
  mlpack::NaiveBayesClassifier<> direct(kCols, kClasses, 0.0);
  direct.Means() = arma::mat(f.theta.data(), kCols, kClasses);
  direct.Variances() = arma::mat(f.var.data(), kCols, kClasses);
  direct.Probabilities() = arma::vec(kPrior);
  arma::Row<size_t> labels;
  arma::mat probabilities;
  direct.Classify(as_points(s.x), labels, probabilities);
  for (const int64_t threads : {1, 4}) {
    const predicted got = predict(f.theta, f.var, kPrior, s.x, kCols, threads);
    ASSERT_EQ(got.status, 0) << got.message;
    EXPECT_EQ(got.labels, codes(labels.begin(), labels.end()));
    EXPECT_EQ(got.probabilities, to_values(probabilities));
  }
}

TEST(NaiveBayes, AnOutputThatIsNotAskedForChangesNothing) {
  const sample s = draw(600);
  const fitted f = fit(s.x, kCols, s.y, kClasses);
  const auto ask = [&](asked wanted) {
    return predict(f.theta, f.var, kPrior, s.x, kCols, 1, wanted);
  };
  const predicted both = ask(asked::both);
  const predicted labels = ask(asked::labels);
  const predicted probabilities = ask(asked::probabilities);
  EXPECT_EQ(labels.status, 0) << labels.message;
  EXPECT_EQ(labels.labels, both.labels);
  EXPECT_EQ(probabilities.status, 0) << probabilities.message;
  EXPECT_EQ(probabilities.probabilities, both.probabilities);
}

// Address Sanitizer keeps freed memory.
#ifndef MLPACKRKT_SANITIZED
double peak_bytes() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return 1024.0 * static_cast<double>(usage.ru_maxrss);
}

bool forget_peak() {
  std::ofstream file("/proc/self/clear_refs");
  file << 5 << std::flush;
  return file.good();
}

TEST(NaiveBayes, PredictingTakesLessMemoryThanItsRows) {
  constexpr size_t cols = 50, rows = 200000;
  const values theta(2 * cols, 0), var(2 * cols, 1), prior = {0.5, 0.5};
  const values x(rows * cols, 1);
  for (const int64_t threads : {1, 8}) {
    if (!forget_peak())
      GTEST_SKIP()
          << "only Linux forgets the peak of the tests before this one";
    const double before = peak_bytes();
    const predicted got =
        predict(theta, var, prior, x, cols, threads, asked::labels);
    ASSERT_EQ(got.status, 0) << got.message;
    EXPECT_LT(peak_bytes() - before, 0.5 * sizeof(double) * rows * cols);
  }
}
#endif

TEST(NaiveBayes, RefusesWhatItCannotFit) {
  const double infinity = std::numeric_limits<double>::infinity();
  const values x = {0, 1, 3, 4};
  const auto refusal = [](const values& points, const codes& y, int64_t classes,
                          double var_smoothing) {
    const fitted got = fit(points, 1, y, classes, var_smoothing);
    EXPECT_NE(got.status, 0);
    return got.message;
  };
  EXPECT_EQ(refusal(x, {0, 0, 2, 1}, 2, 0),
            "y: expected codes from 0 to 1, got 2 at row 2");
  EXPECT_EQ(refusal(x, {0, -1, 1, 1}, 2, 0),
            "y: expected codes from 0 to 1, got -1 at row 1");
  EXPECT_EQ(refusal({}, {}, 2, 0), "X: expected at least 1 row");
  EXPECT_EQ(refusal(x, {0, 0, 0, 0}, 0, 0), "n-classes: expected at least 1");
  EXPECT_EQ(refusal({0, std::nan(""), 3, 4}, {0, 0, 1, 1}, 2, 0),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(refusal({0, 1, -infinity, 4}, {0, 0, 1, 1}, 2, 0),
            "X: expected finite values, got -inf.0 at row 2, column 0");
  EXPECT_EQ(refusal({0, 1e200, 3, 4}, {0, 0, 1, 1}, 2, 0),
            "X: the values are too large for their squares");
  EXPECT_EQ(refusal({0, 20, 0, 20}, {0, 0, 1, 1}, 2, 1e308),
            "var-smoothing: the value is too large for the variances of X");
}

TEST(NaiveBayes, RefusesWhatItCannotPredict) {
  const values theta = {0, 3}, var = {1, 1}, prior = {0.5, 0.5};
  const auto refusal = [&](const values& points, int64_t cols) {
    const predicted got = predict(theta, var, prior, points, cols);
    EXPECT_NE(got.status, 0);
    return got.message;
  };
  EXPECT_EQ(refusal({0, 1}, 2), "X: expected 1 columns, got 2");
  EXPECT_EQ(refusal({0, std::nan("")}, 1),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(refusal({0, 1e200, -1e200}, 1),
            "X: row 1 is too far from every class");
}

TEST(NaiveBayes, AClassWithoutRowsGetsZerosAndChangesNoOther) {
  const sample s = draw(100);
  codes spread = s.y;
  for (int64_t& code : spread)
    code *= 2;
  const fitted dense = fit(s.x, kCols, s.y, kClasses);
  const fitted got = fit(s.x, kCols, spread, 2 * kClasses);
  ASSERT_EQ(got.status, 0) << got.message;
  EXPECT_EQ(got.epsilon, dense.epsilon);
  const auto row_of = [](const values& matrix, size_t row) {
    const auto first = matrix.begin() + static_cast<int64_t>(row * kCols);
    return values(first, first + kCols);
  };
  for (size_t c = 0; c < kClasses; ++c) {
    EXPECT_EQ(got.class_count[2 * c], dense.class_count[c]);
    EXPECT_EQ(row_of(got.theta, 2 * c), row_of(dense.theta, c));
    EXPECT_EQ(row_of(got.var, 2 * c), row_of(dense.var, c));
    EXPECT_EQ(got.class_count[2 * c + 1], 0);
    EXPECT_EQ(row_of(got.theta, 2 * c + 1), values(kCols, 0.0));
    EXPECT_EQ(row_of(got.var, 2 * c + 1), values(kCols, 0.0));
  }
}

}  // namespace
