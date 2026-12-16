#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

constexpr mlpackrkt_kernel kLinear = {MLPACKRKT_KERNEL_LINEAR, 1, 3, 1};

struct kernel_pca {
  mlpackrkt_call call = {1, {}};
  values eigenvalues, eigenvectors, scores;
  int status;

  kernel_pca(const values& x, mlpackrkt_kernel_pca_options options)
      : eigenvalues(options.n_components),
        eigenvectors(options.rows * options.n_components),
        scores(options.rows * options.n_components),
        status(mlpackrkt_kernel_pca_fit(&call, &options, x.data(),
                                        eigenvalues.data(), eigenvectors.data(),
                                        scores.data())) {}
};

struct nystroem {
  mlpackrkt_call call = {1, {}};
  values components, features;
  int status;

  nystroem(const values& x, int64_t rows, int64_t cols, int64_t n_components,
           int64_t selection, mlpackrkt_kernel kernel)
      : components(n_components * cols),
        features(rows * n_components),
        status(mlpackrkt_nystroem_fit(&call, x.data(), rows, cols, n_components,
                                      selection, 0, components.data()) ||
               mlpackrkt_nystroem_transform(&call, &kernel, x.data(), rows,
                                            cols, components.data(),
                                            n_components, features.data())) {}
};

void expect_near(const values& got, const values& want,
                 double tolerance = 1e-12) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i)
    EXPECT_NEAR(got[i], want[i], tolerance) << "element " << i;
}

// The inner products of the rows.
values gram(const values& x, size_t rows) {
  const size_t cols = x.size() / rows;
  values products(rows * rows);
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < rows; ++j)
      for (size_t k = 0; k < cols; ++k)
        products[i * rows + j] += x[i * cols + k] * x[j * cols + k];
  return products;
}

TEST(KernelPca, LinearIsPcaWithZerosForWhatDoesNotVary) {
  kernel_pca fit({7, -3, 8, -1, 9, 1}, {3, 2, 3, kLinear});
  ASSERT_EQ(fit.status, 0);
  expect_near(fit.eigenvalues, {10, 0, 0});
  const double root = std::sqrt(5.0);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_NEAR(std::abs(fit.scores[3 * i]), i == 1 ? 0 : root, 1e-12);
    EXPECT_EQ(fit.scores[3 * i + 1], 0);
    EXPECT_EQ(fit.scores[3 * i + 2], 0);
  }
}

TEST(KernelPca, ConstantRowsAndOverflowsAreRefused) {
  EXPECT_EQ(
      std::string(kernel_pca({1, 2, 1, 2}, {2, 2, 1, kLinear}).call.message),
      "X: every row is the same");
  const values wide = {1e150, 1e150, 1e150, -1e150, 1, 1, 2, 0};
  for (const mlpackrkt_kernel kernel :
       {mlpackrkt_kernel{MLPACKRKT_KERNEL_POLY, 1, 900, 1},
        mlpackrkt_kernel{MLPACKRKT_KERNEL_SIGMOID, 1e10, 3, 1}})
    EXPECT_EQ(std::string(kernel_pca(wide, {4, 2, 1, kernel}).call.message),
              "X: the values are too large for this kernel");
}

TEST(KernelPca, SigmoidOfLargeProductsIsOneOrMinusOne) {
  const mlpackrkt_kernel steep = {MLPACKRKT_KERNEL_SIGMOID, 1e10, 3, 0};
  kernel_pca fit({1e100, -1e100}, {2, 1, 1, steep});
  ASSERT_EQ(fit.status, 0) << fit.call.message;
  expect_near(fit.eigenvalues, {2});
}

TEST(Nystroem, EveryRowGivesTheKernelItself) {
  const values x = {0, 1, 2, 0, 1, 1, 3, 2};
  const mlpackrkt_kernel rbf = {MLPACKRKT_KERNEL_RBF, 0.5, 3, 1};
  nystroem fit(x, 4, 2, 4, MLPACKRKT_NYSTROEM_RANDOM, rbf);
  ASSERT_EQ(fit.status, 0);
  values want(16);
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 4; ++j)
      want[i * 4 + j] =
          std::exp(-0.5 * (std::pow(x[2 * i] - x[2 * j], 2) +
                           std::pow(x[2 * i + 1] - x[2 * j + 1], 2)));
  expect_near(gram(fit.features, 4), want);
}

TEST(Nystroem, EqualRows) {
  for (const int64_t selection :
       {MLPACKRKT_NYSTROEM_RANDOM, MLPACKRKT_NYSTROEM_KMEANS}) {
    nystroem fit({1, 2, 1, 2, 1, 2}, 3, 2, 2, selection, kLinear);
    ASSERT_EQ(fit.status, 0) << fit.call.message;
    // The components' kernel is singular, so the square root of the rounding
    // stays. It depends on the processor.
    expect_near(gram(fit.features, 3), values(9, 5), 1e-6);
  }
}

}  // namespace
