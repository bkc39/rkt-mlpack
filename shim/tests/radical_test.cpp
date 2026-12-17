#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

struct radical {
  mlpackrkt_call call = {1, {}};
  values components, mixing, mean;
  int status;

  radical(const values& x, mlpackrkt_radical_options options)
      : components(options.cols * options.cols),
        mixing(options.cols * options.cols),
        mean(options.cols),
        status(mlpackrkt_radical_fit(&call, &options, x.data(),
                                     components.data(), mixing.data(),
                                     mean.data())) {}
};

TEST(Radical, UnmixesTwoUniformSources) {
  std::mt19937 generator(1);
  std::uniform_real_distribution<> uniform(-1, 1);
  values x;
  for (size_t i = 0; i < 500; ++i) {
    const double a = uniform(generator), b = uniform(generator);
    x.insert(x.end(), {3 * a + b + 5, 2 * b - a - 1});
  }
  radical fit(x, {500, 2, 10, 150, 1, 0, 0.175});
  ASSERT_EQ(fit.status, 0);
  EXPECT_NEAR(fit.mean[0], 5, 0.2);
  // A component has no part of one source or of the other. Whitening alone
  // leaves these turned by 22 degrees.
  for (size_t i = 0; i < 2; ++i) {
    const double of_a =
        std::abs(3 * fit.components[2 * i] - fit.components[2 * i + 1]);
    const double of_b =
        std::abs(fit.components[2 * i] + 2 * fit.components[2 * i + 1]);
    EXPECT_LT(std::min(of_a, of_b), 0.05 * std::max(of_a, of_b));
  }
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 2; ++j)
      EXPECT_NEAR(fit.mixing[2 * i] * fit.components[j] +
                      fit.mixing[2 * i + 1] * fit.components[2 + j],
                  i == j, 1e-12);
}

TEST(Radical, DependentColumnsAreRefused) {
  for (const values& x : {values{1, 2, 2, 4, 5, 10}, values{1, 0, 2, 0, 5, 0}})
    EXPECT_EQ(
        std::string(radical(x, {3, 2, 30, 150, 1, 0, 0.175}).call.message),
        "X: the columns must be linearly independent and of similar scale");
}

}  // namespace
