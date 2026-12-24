#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mlpack/core.hpp>
#include <utility>
#include <vector>

#include "density_entries.hpp"
#include "mlpackrkt.h"
#include "neighbors_entries.hpp"
#include "small_stack.hpp"
#include "tree_on_stack.hpp"

namespace {

using neighbors_entries::distance;
using neighbors_entries::matrix;
using neighbors_entries::model;
using neighbors_entries::outcome;
using neighbors_entries::ranked;
using neighbors_entries::region;
using neighbors_entries::within;
using small_stack::kSmallStack;
using small_stack::on_thread;
using small_stack::on_threads;
using indices = std::vector<int64_t>;

constexpr int64_t kNeighbours = 3;
constexpr size_t kDeepLevels = 1500;
// Under the sanitizers a level of a search takes up to 2 KiB.
#ifdef MLPACKRKT_SANITIZED
constexpr size_t kShallowStack = 4 * kSmallStack;
#else
constexpr size_t kShallowStack = kSmallStack;
#endif

// Each split of mlpack's trees takes off a row or two of a chain.
struct chain {
  int64_t metric;
  int64_t chained;
  int first_power;
  int64_t count;
  bool ones = false;

  int64_t cols() const {
    return chained + ones;
  }

  matrix rows() const {
    matrix x(count * cols(), 0.0);
    for (int64_t row = 0; row < count; ++row) {
      x[row * cols() + row % chained] =
          std::ldexp(1.0, first_power + static_cast<int>(row / chained));
      if (ones)
        x[row * cols() + chained] = 1;
    }
    return x;
  }

  // The cosine chain's rows are their own directions.
  double radius() const {
    return metric == MLPACKRKT_COSINE ? std::ldexp(1.0, -61) : 0.75;
  }

  // Orders rows as the distance does, and for Manhattan and Chebyshev is it.
  double key(const double* a, const double* b) const {
    double total = 0, most = 0, squares = 0;
    for (int64_t col = 0; col < cols(); ++col) {
      const double gap = std::abs(a[col] - b[col]);
      total += gap;
      most = std::max(most, gap);
      squares += gap * gap;
    }
    if (metric == MLPACKRKT_MANHATTAN)
      return total;
    return metric == MLPACKRKT_CHEBYSHEV ? most : squares;
  }

  bool within(const double* a, const double* b) const {
    const double limit =
        metric == MLPACKRKT_COSINE ? std::ldexp(1.0, -60) : radius();
    return key(a, b) <= (metric == MLPACKRKT_EUCLIDEAN ? limit * limit : limit);
  }

  bool exact() const {
    return metric == MLPACKRKT_MANHATTAN || metric == MLPACKRKT_CHEBYSHEV;
  }

  // Two rows differ in at most two columns, which the library adds exactly.
  void expect_reported(const double* a, const double* b, double got) const {
    const double want = distance(a, b, cols(), metric);
    if (metric == MLPACKRKT_COSINE) {
      EXPECT_NEAR(got, want, 1e-12);
    } else {
      EXPECT_EQ(got, want);
    }
  }
};

matrix queries_of(const chain& c, const matrix& x, size_t every = 61) {
  matrix queries;
  for (size_t row = 0; row < x.size() / c.cols(); row += every)
    queries.insert(queries.end(), x.begin() + row * c.cols(),
                   x.begin() + (row + 1) * c.cols());
  return queries;
}

struct answers {
  matrix queries;
  outcome near, far;
  region found;
};

answers ask(const chain& c, const model& fitted, const matrix& queries,
            int64_t threads) {
  const int64_t rows = queries.size() / c.cols();
  return {queries, ranked(fitted, &queries, rows, kNeighbours, threads, false),
          ranked(fitted, &queries, rows, kNeighbours, threads, true),
          within(fitted, &queries, rows, c.radius(), threads)};
}

answers fit_and_ask(const chain& c, const matrix& x) {
  const model fitted = neighbors_entries::fit(x, c.cols(), c.metric);
  if (!fitted)
    return {};
  return ask(c, fitted, queries_of(c, x), 1);
}

void expect_ranked(const chain& c, const matrix& x, const double* query,
                   const outcome& got, int64_t first, bool furthest) {
  matrix all;
  for (size_t row = 0; row < x.size() / c.cols(); ++row)
    all.push_back(c.key(query, &x[row * c.cols()]));
  std::sort(all.begin(), all.end());
  if (furthest)
    std::reverse(all.begin(), all.end());
  indices seen(got.indices.begin() + first,
               got.indices.begin() + first + kNeighbours);
  matrix found;
  for (int64_t i = 0; i < kNeighbours; ++i) {
    const int64_t row = seen[i];
    ASSERT_GE(row, 0);
    ASSERT_LT(row, int64_t(all.size()));
    found.push_back(c.key(query, &x[row * c.cols()]));
    c.expect_reported(query, &x[row * c.cols()], got.distances[first + i]);
  }
  std::sort(found.begin(), found.end());
  if (furthest)
    std::reverse(found.begin(), found.end());
  EXPECT_EQ(found, matrix(all.begin(), all.begin() + kNeighbours));
  std::sort(seen.begin(), seen.end());
  EXPECT_EQ(std::unique(seen.begin(), seen.end()), seen.end());
}

void expect_within(const chain& c, const matrix& x, const double* query,
                   const region& got, int64_t i) {
  std::vector<std::pair<double, int64_t>> all;
  for (size_t row = 0; row < x.size() / c.cols(); ++row)
    if (c.within(query, &x[row * c.cols()]))
      all.emplace_back(c.key(query, &x[row * c.cols()]), row);
  std::sort(all.begin(), all.end());
  const int64_t start = got.starts[i];
  ASSERT_EQ(got.starts[i + 1] - start, int64_t(all.size()));
  indices want, rows(got.found.indices.begin() + start,
                     got.found.indices.begin() + got.starts[i + 1]);
  for (size_t j = 0; j < all.size(); ++j) {
    want.push_back(all[j].second);
    ASSERT_GE(rows[j], 0);
    ASSERT_LT(rows[j], c.count);
    c.expect_reported(query, &x[rows[j] * c.cols()],
                      got.found.distances[start + j]);
  }
  if (c.exact()) {
    EXPECT_EQ(rows, want);
  }
  std::sort(rows.begin(), rows.end());
  std::sort(want.begin(), want.end());
  EXPECT_EQ(rows, want);
}

void expect_brute_force(const chain& c, const matrix& x, const answers& got) {
  ASSERT_EQ(got.near.status, 0) << got.near.message;
  ASSERT_EQ(got.far.status, 0) << got.far.message;
  ASSERT_EQ(got.found.found.status, 0) << got.found.found.message;
  for (int64_t i = 0; i < int64_t(got.queries.size() / c.cols()); ++i) {
    SCOPED_TRACE(testing::Message() << "query " << i);
    const double* query = &got.queries[i * c.cols()];
    expect_ranked(c, x, query, got.near, i * kNeighbours, false);
    expect_ranked(c, x, query, got.far, i * kNeighbours, true);
    expect_within(c, x, query, got.found, i);
  }
}

template <class Tree>
size_t depth_of(const chain& c) {
  const matrix x = c.rows();
  const arma::mat points(x.data(), c.cols(), x.size() / c.cols());
  size_t depth = 0;
  mlpackrkt::on_stack(mlpackrkt::stack_for(0, 1, points.n_cols),
                      [&] { depth = mlpackrkt::tree_depth(Tree(points)); });
  return depth;
}

size_t depth_of(const chain& c) {
  using namespace mlpack;
  if (c.metric == MLPACKRKT_CHEBYSHEV)
    return depth_of<BallTree<ChebyshevDistance, EmptyStatistic, arma::mat>>(c);
  return depth_of<KDTree<EuclideanDistance, EmptyStatistic, arma::mat>>(c);
}

chain at_the_shallow_limit(const chain& deep) {
  chain c = deep;
  int64_t shallow = 1, too_deep = deep.count + 1;
  while (too_deep - shallow > 1) {
    c.count = (shallow + too_deep) / 2;
    (depth_of(c) <= mlpackrkt::kShallowDepth ? shallow : too_deep) = c.count;
  }
  c.count = shallow;
  return c;
}

// The Chebyshev chain stops at 2^40, where a ball tree loses rows (#90).
const std::vector<chain> kDeep = {{MLPACKRKT_MANHATTAN, 10, -1070, 20860},
                                  {MLPACKRKT_CHEBYSHEV, 4, -1070, 4444},
                                  {MLPACKRKT_EUCLIDEAN, 4, -500, 4004},
                                  {MLPACKRKT_COSINE, 8, -500, 3792, true}};

TEST(DeepTrees, AChainFitsAnswersAndFreesFromA512KibThread) {
  for (const chain& c : kDeep) {
    SCOPED_TRACE(testing::Message() << "metric " << c.metric);
    ASSERT_GT(depth_of(c), kDeepLevels);
    const matrix x = c.rows();
    answers got;
    on_thread(kSmallStack, [&] { got = fit_and_ask(c, x); });
    expect_brute_force(c, x, got);
  }
}

TEST(DeepTrees, TreesAtTheShallowLimitAnswerFromSmallStacksOnManyThreads) {
  for (const chain& deep : kDeep) {
    SCOPED_TRACE(testing::Message() << "metric " << deep.metric);
    const chain c = at_the_shallow_limit(deep);
    ASSERT_EQ(depth_of(c), mlpackrkt::kShallowDepth);
    const matrix x = c.rows();
    const model fitted = neighbors_entries::fit(x, c.cols(), c.metric);
    ASSERT_TRUE(fitted);
    std::vector<answers> got(8);
    on_threads(kShallowStack, got.size(), [&](size_t i) {
      got[i] = ask(c, fitted, queries_of(c, x), 1 + i % 4);
    });
    for (const answers& one : got)
      expect_brute_force(c, x, one);
  }
}

void expect_alike(const outcome& one, const outcome& team) {
  ASSERT_EQ(one.status, 0) << one.message;
  ASSERT_EQ(team.status, 0) << team.message;
  EXPECT_EQ(one.distances, team.distances);
  EXPECT_EQ(one.indices, team.indices);
}

TEST(DeepTrees, AChainAnswersAlikeOnOneThreadAndOnATeam) {
  // Manhattan's chain is a kd-tree like Euclidean's, at ten times the cost.
  for (const chain& c : {kDeep[1], kDeep[2], kDeep[3]}) {
    SCOPED_TRACE(testing::Message() << "metric " << c.metric);
    const matrix x = c.rows(), queries = queries_of(c, x, c.count / 1000);
    const model fitted = neighbors_entries::fit(x, c.cols(), c.metric);
    ASSERT_TRUE(fitted);
    const answers one = ask(c, fitted, queries, 1),
                  team = ask(c, fitted, queries, 4);
    expect_alike(one.near, team.near);
    expect_alike(one.far, team.far);
    expect_alike(one.found.found, team.found.found);
    EXPECT_EQ(one.found.starts, team.found.starts);
  }
  const chain c = kDeep[2];
  const matrix x = c.rows(), queries = queries_of(c, x, c.count / 1000);
  const density_entries::model fitted = density_entries::fit(x, c.cols());
  for (const int64_t kernel : density_entries::kernels) {
    SCOPED_TRACE(testing::Message() << "kernel " << kernel);
    const auto one =
        density_entries::densities(fitted, queries, c.cols(), {kernel}, 1);
    const auto team =
        density_entries::densities(fitted, queries, c.cols(), {kernel}, 4);
    ASSERT_EQ(one.message, "");
    ASSERT_EQ(team.message, "");
    EXPECT_EQ(one.densities, team.densities);
  }
}

TEST(DeepTrees, DensityOfAChainFromA512KibThreadIsTheSumOverItsRows) {
  const chain c = kDeep[2];
  ASSERT_GT(depth_of(c), kDeepLevels);
  const matrix x = c.rows(), queries = queries_of(c, x);
  for (const int64_t kernel : density_entries::kernels) {
    SCOPED_TRACE(testing::Message() << "kernel " << kernel);
    density_entries::outcome got;
    on_thread(kSmallStack, [&] {
      got = density_entries::densities(density_entries::fit(x, c.cols()),
                                       queries, c.cols(), {kernel});
    });
    ASSERT_EQ(got.message, "");
    for (size_t i = 0; i < got.densities.size(); ++i) {
      SCOPED_TRACE(testing::Message() << "query " << i);
      const double want = density_entries::log_sum(x, &queries[i * c.cols()],
                                                   c.cols(), {kernel});
      if (kernel == MLPACKRKT_TOPHAT) {
        EXPECT_EQ(got.densities[i], want);
      } else {
        EXPECT_NEAR(got.densities[i], want, 1e-9);
      }
    }
  }
}

}  // namespace
