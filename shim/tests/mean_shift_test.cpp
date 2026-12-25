#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "chains.hpp"
#include "mlpackrkt.h"
#include "small_stack.hpp"

namespace {

using matrix = std::vector<double>;
using labels_type = std::vector<int64_t>;

struct fit {
  mlpackrkt_call call = {1, {}};
  matrix centroids;
  labels_type labels;
  int64_t n_iter = -1;
  int status = -1;
};

mlpackrkt_mean_shift_options options_for(int64_t rows, int64_t cols,
                                         double bandwidth) {
  return {rows, cols, 0, 0, 1, 1, 300, bandwidth};
}

fit run(mlpackrkt_mean_shift_options options, const matrix& x,
        const matrix& seeds = {}, int64_t threads = 1) {
  fit result;
  result.call.threads = threads;
  options.n_seeds = static_cast<int64_t>(seeds.size()) / options.cols;
  result.centroids.assign(std::max(x.size(), seeds.size()), NAN);
  result.labels.assign(options.rows, -2);
  int64_t n_clusters = 0;
  result.status = mlpackrkt_mean_shift_fit(
      &result.call, &options, x.data(), seeds.empty() ? nullptr : seeds.data(),
      result.centroids.data(), result.labels.data(), &n_clusters,
      &result.n_iter);
  result.centroids.resize(n_clusters * options.cols);
  return result;
}

std::string refusal(const mlpackrkt_mean_shift_options& options,
                    const matrix& x, const matrix& seeds = {}) {
  const fit result = run(options, x, seeds);
  EXPECT_EQ(result.status, 1);
  return result.call.message;
}

matrix blobs(int64_t rows, int64_t cols, int64_t centres) {
  std::mt19937_64 generator(1);
  std::normal_distribution<double> normal;
  matrix x(rows * cols);
  for (int64_t row = 0; row < rows; ++row)
    for (int64_t col = 0; col < cols; ++col)
      x[row * cols + col] =
          normal(generator) + (col == 0 ? 12.0 * (row % centres) : 0.0);
  return x;
}

double bandwidth_of(const matrix& x, int64_t cols, double quantile,
                    int64_t n_samples, int64_t seed = 0, int64_t threads = 1) {
  mlpackrkt_call call = {threads, {}};
  double found = -1;
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  EXPECT_EQ(mlpackrkt_estimate_bandwidth(&call, x.data(), rows, cols, n_samples,
                                         quantile, seed, &found),
            0)
      << call.message;
  return found;
}

const matrix kLine = {0, 1, 2, 10, 11, 12, 13, 30};

TEST(MeanShiftFit, OrdersCentroidsByTheSamplesNearThem) {
  const fit result = run(options_for(8, 1, 4), kLine);
  ASSERT_EQ(result.status, 0) << result.call.message;
  EXPECT_EQ(result.centroids, (matrix{11.5, 1, 30}));
  EXPECT_EQ(result.labels, (labels_type{1, 1, 1, 0, 0, 0, 0, 2}));
}

TEST(MeanShiftFit, LeavesOutFarSamplesWhenAsked) {
  mlpackrkt_mean_shift_options options = options_for(8, 1, 4);
  const fit all = run(options, kLine, {11});
  EXPECT_EQ(all.centroids, (matrix{11.5}));
  EXPECT_EQ(all.labels, labels_type(8, 0));
  options.cluster_all = 0;
  EXPECT_EQ(run(options, kLine, {11}).labels,
            (labels_type{-1, -1, -1, 0, 0, 0, 0, -1}));
}

TEST(MeanShiftFit, SkipsSeedsFarFromEverySample) {
  const fit result = run(options_for(8, 1, 4), kLine, {1000, 0, -500});
  ASSERT_EQ(result.status, 0) << result.call.message;
  EXPECT_EQ(result.centroids, (matrix{1}));
  EXPECT_EQ(refusal(options_for(8, 1, 4), kLine, {1000}),
            "seeds: no sample is within the bandwidth of any");
}

TEST(MeanShiftFit, BinsFindTheSameCentres) {
  const matrix x = blobs(2000, 2, 4);
  mlpackrkt_mean_shift_options options = options_for(2000, 2, 3);
  const fit all = run(options, x);
  options.bin_seeding = 1;
  const fit binned = run(options, x);
  ASSERT_EQ(all.centroids.size(), 8u);
  ASSERT_EQ(binned.centroids.size(), 8u);
  EXPECT_EQ(all.labels, binned.labels);
  options.min_bin_freq = 2001;
  EXPECT_EQ(refusal(options, x),
            "min-bin-freq: no bin has 2001 samples; lower it, or raise the "
            "bandwidth");
}

TEST(MeanShiftFit, StopsAtTheIterationLimit) {
  const matrix x = blobs(500, 2, 2);
  mlpackrkt_mean_shift_options options = options_for(500, 2, 1.5);
  const int64_t free = run(options, x).n_iter;
  ASSERT_GT(free, 3);
  options.max_iter = 3;
  const fit limited = run(options, x);
  EXPECT_EQ(limited.n_iter, 3);
  EXPECT_FALSE(limited.centroids.empty());
}

TEST(MeanShiftFit, GivesOneResultOnAnyNumberOfThreads) {
  const matrix x = blobs(4000, 3, 5);
  const mlpackrkt_mean_shift_options options = options_for(4000, 3, 2);
  const fit alone = run(options, x);
  for (const int64_t threads : {2, 8}) {
    const fit shared = run(options, x, {}, threads);
    EXPECT_EQ(shared.centroids, alone.centroids);
    EXPECT_EQ(shared.labels, alone.labels);
    EXPECT_EQ(shared.n_iter, alone.n_iter);
  }
}

// The centre of the rows below 1 is too far from those of 0.5 to count them.
void expect_chain_clusters(const chains::chain& c, const matrix& x,
                           const fit& got) {
  const int64_t below = c.below_1(), near = below - c.cols;
  ASSERT_EQ(got.status, 0) << got.call.message;
  ASSERT_EQ(got.centroids.size(), size_t((1 + c.count - below) * c.cols));
  for (int64_t col = 0; col < c.cols; ++col) {
    double total = 0;
    for (int64_t row = 0; row < near; ++row)
      total += x[row * c.cols + col];
    EXPECT_NEAR(got.centroids[col], total / near, 1e-12);
  }
  for (int64_t row = 0; row < c.count; ++row) {
    if (row < below) {
      ASSERT_EQ(got.labels[row], 0) << row;
      continue;
    }
    ASSERT_GT(got.labels[row], 0) << row;
    ASSERT_TRUE(std::equal(&x[row * c.cols], &x[row * c.cols] + c.cols,
                           &got.centroids[got.labels[row] * c.cols]))
        << row;
  }
}

TEST(MeanShiftFit, ClustersAChainFromA512KibThread) {
  for (const chains::chain& c : chains::kDeep) {
    SCOPED_TRACE(testing::Message() << c.count << "x" << c.cols);
    ASSERT_GT(chains::depth_of(c), 2 * mlpackrkt::kShallowDepth);
    const matrix x = c.rows();
    fit result;
    small_stack::on_thread(small_stack::kSmallStack, [&] {
      result = run(options_for(c.count, c.cols, chains::kReach), x, {}, 4);
    });
    expect_chain_clusters(c, x, result);
  }
}

TEST(MeanShiftFit, RefusesBadInput) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(refusal(options_for(2, 1, 1), {0, nan}),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(refusal(options_for(2, 1, 1), {0, 1}, {nan}),
            "seeds: expected finite values, got +nan.0 at row 0, column 0");
  mlpackrkt_mean_shift_options tiny = options_for(2, 1, 1e-300);
  tiny.bin_seeding = 1;
  EXPECT_EQ(refusal(tiny, {1e9, 2e9}),
            "bandwidth: the value is too small for its square");
  EXPECT_EQ(refusal(options_for(2, 1, 0), {0, 1}),
            "bandwidth: expected more than 0");
}

TEST(EstimateBandwidth, AveragesTheDistanceToANeighbour) {
  EXPECT_EQ(bandwidth_of({0, 1, 3, 7}, 1, 0.5, 4), (1 + 1 + 2 + 4) / 4.0);
  EXPECT_EQ(bandwidth_of({0, 1, 3, 7}, 1, 1, 4), (7 + 6 + 4 + 7) / 4.0);
  EXPECT_EQ(bandwidth_of({0, 1, 3, 7}, 1, 0, 4), 0);
}

TEST(EstimateBandwidth, TakesAChainFromA512KibThread) {
  const chains::chain c = chains::kDeep[1];
  const matrix x = c.rows();
  double found = 0;
  small_stack::on_thread(small_stack::kSmallStack, [&] {
    found = bandwidth_of(x, c.cols, 0.1, c.count);
  });
  EXPECT_EQ(found, bandwidth_of(x, c.cols, 0.1, c.count));
}

TEST(EstimateBandwidth, DrawsFromAllRows) {
  const matrix x = blobs(4000, 2, 1);
  const double all = bandwidth_of(x, 2, 0.3, 4000);
  EXPECT_EQ(all, bandwidth_of(x, 2, 0.3, 4000, 1, 8));
  const double some = bandwidth_of(x, 2, 0.3, 1000);
  EXPECT_NE(some, all);
  EXPECT_NE(some, bandwidth_of(x, 2, 0.3, 1000, 1));
  EXPECT_EQ(some, bandwidth_of(x, 2, 0.3, 1000, 0, 8));
  EXPECT_NEAR(some, all, 0.1 * all);
}

}  // namespace
