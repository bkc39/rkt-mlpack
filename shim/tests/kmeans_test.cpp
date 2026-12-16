#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "mlpackrkt.h"

namespace {

using matrix = std::vector<double>;

constexpr int64_t kAlgorithms[] = {MLPACKRKT_KMEANS_LLOYD,
                                   MLPACKRKT_KMEANS_ELKAN,
                                   MLPACKRKT_KMEANS_PELLEG_MOORE};

struct fit {
  mlpackrkt_call call = {1, {}};
  matrix centroids;
  std::vector<int64_t> labels;
  double inertia = -1;
  int64_t n_iter = -1;
  int status = -1;
};

mlpackrkt_kmeans_options options_for(int64_t rows, int64_t cols, int64_t k) {
  return {
      rows, cols, k, MLPACKRKT_KMEANS_PLUS_PLUS, 1, 300, MLPACKRKT_KMEANS_LLOYD,
      0,    1e-4};
}

fit run(const mlpackrkt_kmeans_options& options, const matrix& x,
        const matrix& given = {}, int64_t threads = 1) {
  fit result;
  result.call.threads = threads;
  result.centroids.assign(
      std::max<int64_t>(options.n_clusters, 0) * options.cols, NAN);
  std::copy(given.begin(), given.end(), result.centroids.begin());
  result.labels.assign(options.rows, -1);
  result.status = mlpackrkt_kmeans_fit(
      &result.call, &options, x.data(), result.centroids.data(),
      result.labels.data(), &result.inertia, &result.n_iter);
  return result;
}

std::string refusal(const mlpackrkt_kmeans_options& options, const matrix& x,
                    const matrix& given = {}) {
  const fit result = run(options, x, given);
  EXPECT_EQ(result.status, 1);
  return result.call.message;
}

matrix noise(int64_t rows, int64_t cols) {
  std::mt19937_64 generator(1);
  std::normal_distribution<double> normal;
  matrix x(rows * cols);
  for (double& value : x)
    value = normal(generator);
  return x;
}

const matrix kTwoSquares = {0,  0,  0,  2,  2,  0,  2,  2,
                            10, 10, 10, 12, 12, 10, 12, 12};

TEST(KMeansFit, SeparatesTwoSquares) {
  for (const int64_t algorithm : kAlgorithms) {
    mlpackrkt_kmeans_options options = options_for(8, 2, 2);
    options.algorithm = algorithm;
    options.init = MLPACKRKT_KMEANS_GIVEN;
    const fit result = run(options, kTwoSquares, {0, 0, 12, 12});
    ASSERT_EQ(result.status, 0) << result.call.message;
    EXPECT_EQ(result.labels, (std::vector<int64_t>{0, 0, 0, 0, 1, 1, 1, 1}));
    EXPECT_EQ(result.centroids, (matrix{1, 1, 11, 11}));
    EXPECT_EQ(result.inertia, 16);
    EXPECT_EQ(result.n_iter, 2);
  }
}

TEST(KMeansFit, HandlesOneRowOneColumnAndOneClusterPerRow) {
  for (const int64_t algorithm : kAlgorithms) {
    mlpackrkt_kmeans_options one = options_for(1, 1, 1);
    one.algorithm = algorithm;
    const fit single = run(one, {3});
    ASSERT_EQ(single.status, 0) << single.call.message;
    EXPECT_EQ(single.centroids, matrix{3});
    EXPECT_EQ(single.inertia, 0);

    mlpackrkt_kmeans_options all = options_for(8, 2, 8);
    all.algorithm = algorithm;
    const fit every = run(all, kTwoSquares);
    ASSERT_EQ(every.status, 0) << every.call.message;
    EXPECT_EQ(every.inertia, 0);
    EXPECT_EQ(
        std::set<int64_t>(every.labels.begin(), every.labels.end()).size(), 8u);
  }
}

TEST(KMeansFit, MovesToTheMeanOfEqualRows) {
  for (const int64_t algorithm : kAlgorithms) {
    mlpackrkt_kmeans_options options = options_for(100, 1, 1);
    options.algorithm = algorithm;
    options.init = MLPACKRKT_KMEANS_GIVEN;
    const fit result = run(options, matrix(100, 5), {3});
    ASSERT_EQ(result.status, 0) << result.call.message;
    EXPECT_EQ(result.centroids, matrix{5});
  }
}

TEST(KMeansFit, GivesAnEmptyClusterTheFarthestPoint) {
  for (const int64_t algorithm : kAlgorithms) {
    mlpackrkt_kmeans_options options = options_for(5, 1, 3);
    options.algorithm = algorithm;
    options.init = MLPACKRKT_KMEANS_GIVEN;
    const fit result = run(options, {0, 1, 2, 50, 100}, {0, 99, 1e6});
    ASSERT_EQ(result.status, 0) << result.call.message;
    EXPECT_EQ(result.labels, (std::vector<int64_t>{0, 0, 0, 2, 1}));
    EXPECT_EQ(result.centroids, (matrix{1, 100, 50}));
  }
}

TEST(KMeansFit, MovesAClusterLeftEmptyToTheLargest) {
  struct example {
    matrix x;
    matrix init;
    matrix centroids;
    int64_t n_iter;
  };
  const example examples[] = {
      // Every row is on a centre, so none is moved.
      {{0, 0, 0, 5}, {0, 5, 1000}, {0, 5, 0}, 2},
      // scikit-learn leaves the sum of the largest cluster here, not its mean.
      {{1, 1, 1, 5}, {1000, 1, 5}, {1, 1, 5}, 2},
      // The second cluster gives away its only row.
      {{0, 1, 1.25, 3, 50}, {1, 40, 1000, 2000}, {1.125, 0, 50, 3}, 3}};
  for (const example& example : examples) {
    for (const int64_t algorithm : kAlgorithms) {
      const int64_t clusters = example.init.size();
      mlpackrkt_kmeans_options options =
          options_for(example.x.size(), 1, clusters);
      options.algorithm = algorithm;
      options.init = MLPACKRKT_KMEANS_GIVEN;
      options.tol = 0;
      const fit result = run(options, example.x, example.init);
      ASSERT_EQ(result.status, 0) << result.call.message;
      EXPECT_EQ(result.centroids, example.centroids);
      EXPECT_EQ(result.n_iter, example.n_iter);
    }
  }
}

TEST(KMeansFit, KeepsFiniteCentresWithFewerDistinctPointsThanClusters) {
  const matrix x = {1, 1, 1, 1, 5, 5};
  for (const int64_t algorithm : kAlgorithms) {
    for (const int64_t init :
         {MLPACKRKT_KMEANS_PLUS_PLUS, MLPACKRKT_KMEANS_RANDOM}) {
      mlpackrkt_kmeans_options options = options_for(6, 1, 4);
      options.algorithm = algorithm;
      options.init = init;
      options.n_init = 5;
      const fit result = run(options, x);
      ASSERT_EQ(result.status, 0) << result.call.message;
      EXPECT_EQ(result.inertia, 0);
      for (const double centre : result.centroids)
        EXPECT_TRUE(centre == 1 || centre == 5) << centre;
    }
  }
}

TEST(KMeansFit, StopsAtATolerance0) {
  const matrix x = noise(50000, 8);
  mlpackrkt_kmeans_options options = options_for(50000, 8, 10);
  options.tol = 0;
  options.max_iter = 5000;
  options.init = MLPACKRKT_KMEANS_GIVEN;
  const matrix given(x.begin(), x.begin() + 10 * 8);
  const fit lloyd = run(options, x, given, 4);
  EXPECT_LT(lloyd.n_iter, 1000);
  for (const int64_t algorithm : kAlgorithms) {
    options.algorithm = algorithm;
    const fit result = run(options, x, given, 4);
    EXPECT_EQ(result.n_iter, lloyd.n_iter);
    EXPECT_EQ(result.labels, lloyd.labels);
  }
}

// The sum of these rows cancels, so its rounding is large beside the centre.
TEST(KMeansFit, StopsAtATolerance0AroundTheOrigin) {
  constexpr int64_t kRows = 800000;
  matrix x = noise(kRows, 4);
  for (double& value : x)
    value *= 1e5;
  mlpackrkt_kmeans_options options = options_for(kRows, 4, 1);
  options.tol = 0;
  options.max_iter = 20;
  for (const int64_t algorithm : kAlgorithms) {
    options.algorithm = algorithm;
    const fit result = run(options, x, {}, 4);
    ASSERT_EQ(result.status, 0) << result.call.message;
    EXPECT_EQ(result.n_iter, 2);
  }
}

TEST(KMeansFit, RepeatsExactlyOnAnyNumberOfThreads) {
  const matrix x = noise(50000, 20);
  for (const int64_t init :
       {MLPACKRKT_KMEANS_PLUS_PLUS, MLPACKRKT_KMEANS_RANDOM}) {
    mlpackrkt_kmeans_options options = options_for(50000, 20, 8);
    options.init = init;
    options.n_init = 2;
    options.max_iter = 5;
    const fit first = run(options, x, {}, 1);
    for (const int64_t threads : {1, 2, 3, 4, 4, 4, 8}) {
      const fit again = run(options, x, {}, threads);
      EXPECT_EQ(again.centroids, first.centroids);
      EXPECT_EQ(again.labels, first.labels);
      EXPECT_EQ(again.inertia, first.inertia);
      EXPECT_EQ(again.n_iter, first.n_iter);
    }
    options.random_state = 1;
    EXPECT_NE(run(options, x).centroids, first.centroids);
  }
}

// Eight far groups, in order. mlpack's own k-means++ draws from the first group
// only, and leaves the others to share a centre.
TEST(KMeansFit, DrawsStartingCentresFromAllRows) {
  matrix x = noise(800, 1);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] += 1000.0 * static_cast<double>(i / 100);
  for (int64_t seed = 0; seed < 20; ++seed) {
    mlpackrkt_kmeans_options options = options_for(800, 1, 8);
    options.random_state = seed;
    options.max_iter = 1;
    const fit result = run(options, x);
    const std::set<int64_t> found(result.labels.begin(), result.labels.end());
    EXPECT_EQ(found.size(), 8u);
    EXPECT_LT(result.inertia, 1600);
  }
}

// After one iteration two clusters of 0, 1 ... 799 meet halfway between the
// rows drawn, and their means add up to that plus 399.5.
TEST(KMeansFit, DrawsRandomStartsFromAllRows) {
  matrix x(800);
  std::iota(x.begin(), x.end(), 0);
  std::vector<double> halfway;
  for (int64_t seed = 0; seed < 50; ++seed) {
    mlpackrkt_kmeans_options options = options_for(800, 1, 2);
    options.init = MLPACKRKT_KMEANS_RANDOM;
    options.random_state = seed;
    options.max_iter = 1;
    const fit result = run(options, x);
    halfway.push_back(result.centroids[0] + result.centroids[1] - 399.5);
  }
  EXPECT_LT(*std::min_element(halfway.begin(), halfway.end()), 200);
  EXPECT_GT(*std::max_element(halfway.begin(), halfway.end()), 600);
}

TEST(KMeansFit, MoreStartsNeverRaiseTheInertia) {
  const matrix x = noise(300, 2);
  mlpackrkt_kmeans_options options = options_for(300, 2, 8);
  options.init = MLPACKRKT_KMEANS_RANDOM;
  double before = run(options, x).inertia;
  const double first = before;
  for (const int64_t starts : {2, 5, 20}) {
    options.n_init = starts;
    const double now = run(options, x).inertia;
    EXPECT_LE(now, before);
    before = now;
  }
  EXPECT_LT(before, first);
}

TEST(KMeansFit, RefusesWhatItCannotCluster) {
  mlpackrkt_kmeans_options options = options_for(8, 2, 9);
  EXPECT_EQ(refusal(options, kTwoSquares),
            "n-clusters: expected at most the 8 rows of X, got 9");
  options = options_for(2, 2, 1);
  EXPECT_EQ(refusal(options, {0, 1, 2, NAN}),
            "X: expected finite values, got +nan.0 at row 1, column 1");
  EXPECT_EQ(refusal(options, {0, 1, 2, 1e200}),
            "X: the values are too large for their squared distances");
  options.init = MLPACKRKT_KMEANS_GIVEN;
  EXPECT_EQ(refusal(options, {0, 1, 2, 3}, {INFINITY, 0}),
            "init: expected finite values, got +inf.0 at row 0, column 0");
  for (const int64_t algorithm : kAlgorithms) {
    options.algorithm = algorithm;
    EXPECT_EQ(refusal(options, {0, 1, 2, 3}, {1e200, 0}),
              "init: the values are too large for their squared distances");
  }
  options.init = 7;
  EXPECT_EQ(refusal(options, {0, 1, 2, 3}), "init: unknown code 7");
  options = options_for(2, 2, 1);
  options.algorithm = 7;
  EXPECT_EQ(refusal(options, {0, 1, 2, 3}), "algorithm: unknown code 7");
}

TEST(KMeansPredict, AgreesWithTheFitAndTheDistances) {
  const matrix x = noise(500, 3);
  const fit fitted = run(options_for(500, 3, 4), x);
  mlpackrkt_call call = {2, {}};
  std::vector<int64_t> labels(500);
  double inertia = 0;
  ASSERT_EQ(
      mlpackrkt_kmeans_predict(&call, x.data(), 500, 3, fitted.centroids.data(),
                               4, labels.data(), &inertia),
      0);
  EXPECT_EQ(labels, fitted.labels);
  EXPECT_EQ(inertia, fitted.inertia);

  matrix distances(500 * 4);
  ASSERT_EQ(
      mlpackrkt_kmeans_transform(&call, x.data(), 500, 3,
                                 fitted.centroids.data(), 4, distances.data()),
      0);
  double total = 0;
  for (int64_t i = 0; i < 500; ++i) {
    const auto row = distances.begin() + i * 4;
    const auto least = std::min_element(row, row + 4);
    EXPECT_EQ(least - row, labels[i]);
    total += *least * *least;
  }
  EXPECT_NEAR(total, inertia, 1e-9 * inertia);
}

TEST(KMeansPredict, RefusesCentresWhoseDistancesOverflow) {
  const matrix x = {0, 1, 2};
  const matrix far = {1e200, -1e200};
  const std::string message =
      "centroids: the values are too large for their squared distances";
  mlpackrkt_call call = {1, {}};
  std::vector<int64_t> labels(3);
  double inertia = 0;
  EXPECT_EQ(mlpackrkt_kmeans_predict(&call, x.data(), 3, 1, far.data(), 2,
                                     labels.data(), &inertia),
            1);
  EXPECT_EQ(call.message, message);
  matrix distances(6);
  EXPECT_EQ(mlpackrkt_kmeans_transform(&call, x.data(), 3, 1, far.data(), 2,
                                       distances.data()),
            1);
  EXPECT_EQ(call.message, message);
}

}  // namespace
