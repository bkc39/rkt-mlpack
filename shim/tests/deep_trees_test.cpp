#include <gtest/gtest.h>
#include <pthread.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mlpack/core.hpp>
#include <string>
#include <utility>
#include <vector>

#include "mlpackrkt.h"
#include "tree_depth.hpp"

namespace {

using matrix = std::vector<double>;
using indices = std::vector<int64_t>;

// What macOS gives a secondary thread.
constexpr size_t kSmallStack = 512 * 1024;
// A level of a search takes four times as much stack under ASan.
#ifdef __SANITIZE_ADDRESS__
constexpr size_t kShallowStack = 4 * kSmallStack;
#else
constexpr size_t kShallowStack = kSmallStack;
#endif

// Calls body(i) for each i below `count`, each on a thread of its own with a
// stack of `bytes`, all at once.
void on_threads(size_t bytes, size_t count,
                const std::function<void(size_t)>& body) {
  struct job {
    const std::function<void(size_t)>* body;
    size_t i;
  };
  std::vector<job> jobs(count);
  std::vector<pthread_t> threads(count);
  pthread_attr_t attributes;
  ASSERT_EQ(pthread_attr_init(&attributes), 0);
  ASSERT_EQ(pthread_attr_setstacksize(&attributes, bytes), 0);
  for (size_t i = 0; i < count; ++i) {
    jobs[i] = {&body, i};
    ASSERT_EQ(pthread_create(
                  &threads[i], &attributes,
                  [](void* argument) -> void* {
                    const job& work = *static_cast<job*>(argument);
                    (*work.body)(work.i);
                    return nullptr;
                  },
                  &jobs[i]),
              0);
  }
  pthread_attr_destroy(&attributes);
  for (pthread_t thread : threads)
    pthread_join(thread, nullptr);
}

// `n` rows, of which row r is 2^(lo + r / chained) in column r % chained and
// 0 in the others, and with `ones`, 1 in a last column. Each split of mlpack's
// trees takes off a row or two, and every distance between two rows is exact
// up to a rounding that keeps their order.
struct chain {
  int64_t metric;
  int64_t chained;
  int lo;
  int64_t n;
  bool ones = false;

  int64_t cols() const {
    return chained + ones;
  }

  matrix rows() const {
    matrix x(n * cols(), 0.0);
    for (int64_t row = 0; row < n; ++row) {
      x[row * cols() + row % chained] =
          std::ldexp(1.0, lo + static_cast<int>(row / chained));
      if (ones)
        x[row * cols() + chained] = 1;
    }
    return x;
  }

  // The radius of the region queries, of which the rows are their own
  // directions for cosine distances: half the square of 2^-30.
  double radius() const {
    return metric == MLPACKRKT_COSINE ? std::ldexp(1.0, -61) : 0.75;
  }

  // The order of the distances, and for Manhattan and Chebyshev distances the
  // distances, exactly.
  double apart(const double* a, const double* b) const {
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
    return apart(a, b) <= (metric == MLPACKRKT_EUCLIDEAN ? limit * limit
                                                         : limit);
  }

  bool exact() const {
    return metric == MLPACKRKT_MANHATTAN || metric == MLPACKRKT_CHEBYSHEV;
  }
};

struct answers {
  std::string message;
  matrix queries;
  matrix near_distances, far_distances, within_distances;
  indices near, far, starts, found;
};

constexpr int64_t kNeighbours = 3;

// Every 61st row as a query.
matrix queries_of(const chain& c, const matrix& x) {
  matrix queries;
  for (size_t row = 0; row < x.size() / c.cols(); row += 61)
    queries.insert(queries.end(), x.begin() + row * c.cols(),
                   x.begin() + (row + 1) * c.cols());
  return queries;
}

void answer(const chain& c, const mlpackrkt_neighbors* fitted, answers& got,
            int64_t threads) {
  const int64_t q = got.queries.size() / c.cols();
  mlpackrkt_call call = {threads, {}};
  got.near_distances.assign(q * kNeighbours, -1);
  got.far_distances.assign(q * kNeighbours, -1);
  got.near.assign(q * kNeighbours, -1);
  got.far.assign(q * kNeighbours, -1);
  got.starts.assign(q + 1, -1);
  const bool done =
      mlpackrkt_neighbors_ranked(&call, fitted, got.queries.data(), q,
                                 kNeighbours, 0, got.near_distances.data(),
                                 got.near.data()) == 0 &&
      mlpackrkt_neighbors_ranked(&call, fitted, got.queries.data(), q,
                                 kNeighbours, 1, got.far_distances.data(),
                                 got.far.data()) == 0 &&
      mlpackrkt_neighbors_count_within(&call, fitted, got.queries.data(), q,
                                       c.radius(), got.starts.data()) == 0;
  if (done) {
    got.within_distances.assign(got.starts.back(), -1);
    got.found.assign(got.starts.back(), -1);
    if (mlpackrkt_neighbors_within(&call, fitted, got.queries.data(), q,
                                   c.radius(), got.starts.data(),
                                   got.within_distances.data(),
                                   got.found.data()) == 0)
      return;
  }
  got.message = call.message;
  if (got.message.empty())
    got.message = "no answer";
}

// Fits the chain, answers and frees it.
answers fit_and_answer(const chain& c, const matrix& x) {
  answers got;
  got.queries = queries_of(c, x);
  mlpackrkt_call call = {1, {}};
  mlpackrkt_neighbors* fitted = nullptr;
  if (mlpackrkt_neighbors_fit(&call, x.data(), x.size() / c.cols(), c.cols(),
                              c.metric, &fitted)) {
    got.message = call.message;
    return got;
  }
  answer(c, fitted, got, 1);
  mlpackrkt_neighbors_free(fitted);
  return got;
}

void expect_ranked(const chain& c, const matrix& x, const double* query,
                   const double* distances, const int64_t* rows,
                   bool furthest) {
  matrix all;
  for (size_t row = 0; row < x.size() / c.cols(); ++row)
    all.push_back(c.apart(query, &x[row * c.cols()]));
  std::sort(all.begin(), all.end());
  if (furthest)
    std::reverse(all.begin(), all.end());
  indices seen(rows, rows + kNeighbours);
  matrix found;
  for (const int64_t row : seen) {
    ASSERT_GE(row, 0);
    ASSERT_LT(row, int64_t(all.size()));
    found.push_back(c.apart(query, &x[row * c.cols()]));
  }
  if (c.exact()) {
    EXPECT_EQ(matrix(distances, distances + kNeighbours), found);
  }
  std::sort(found.begin(), found.end());
  if (furthest)
    std::reverse(found.begin(), found.end());
  EXPECT_EQ(found, matrix(all.begin(), all.begin() + kNeighbours));
  std::sort(seen.begin(), seen.end());
  EXPECT_EQ(std::unique(seen.begin(), seen.end()), seen.end());
}

void expect_within(const chain& c, const matrix& x, const double* query,
                   const answers& got, int64_t i) {
  std::vector<std::pair<double, int64_t>> all;
  for (size_t row = 0; row < x.size() / c.cols(); ++row)
    if (c.within(query, &x[row * c.cols()]))
      all.emplace_back(c.apart(query, &x[row * c.cols()]), row);
  std::sort(all.begin(), all.end());
  ASSERT_EQ(got.starts[i + 1] - got.starts[i], int64_t(all.size()));
  indices want, rows(got.found.begin() + got.starts[i],
                     got.found.begin() + got.starts[i + 1]);
  matrix distances;
  for (const auto& [distance, row] : all) {
    distances.push_back(distance);
    want.push_back(row);
  }
  if (c.exact()) {
    EXPECT_EQ(rows, want);
    EXPECT_EQ(matrix(got.within_distances.begin() + got.starts[i],
                     got.within_distances.begin() + got.starts[i + 1]),
              distances);
  }
  std::sort(rows.begin(), rows.end());
  std::sort(want.begin(), want.end());
  EXPECT_EQ(rows, want);
}

// Brute force over the rows.
void expect_brute_force(const chain& c, const matrix& x, const answers& got) {
  ASSERT_EQ(got.message, "");
  for (int64_t i = 0; i < int64_t(got.queries.size() / c.cols()); ++i) {
    SCOPED_TRACE(testing::Message() << "query " << i);
    const double* query = &got.queries[i * c.cols()];
    const int64_t first = i * kNeighbours;
    expect_ranked(c, x, query, &got.near_distances[first], &got.near[first],
                  false);
    expect_ranked(c, x, query, &got.far_distances[first], &got.far[first],
                  true);
    expect_within(c, x, query, got, i);
  }
}

// Measured on a stack for the chain's rows, as the library builds it.
template <class Tree>
size_t depth_of(const chain& c) {
  const matrix x = c.rows();
  const arma::mat points(x.data(), c.cols(), x.size() / c.cols());
  size_t depth = 0;
  mlpackrkt::on_stack(mlpackrkt::stack_for(0, 1, points.n_cols), [&] {
    depth = mlpackrkt::tree_depth(Tree(points));
  });
  return depth;
}

size_t depth_of(const chain& c) {
  using namespace mlpack;
  if (c.metric == MLPACKRKT_CHEBYSHEV)
    return depth_of<BallTree<ChebyshevDistance, EmptyStatistic, arma::mat>>(c);
  return depth_of<KDTree<EuclideanDistance, EmptyStatistic, arma::mat>>(c);
}

// The first rows of the chain, as many as are no deeper than kShallowDepth.
chain at_the_shallow_limit(const chain& deep) {
  chain c = deep;
  int64_t shallow = 1, too_deep = deep.n + 1;
  while (too_deep - shallow > 1) {
    c.n = (shallow + too_deep) / 2;
    (depth_of(c) <= mlpackrkt::kShallowDepth ? shallow : too_deep) = c.n;
  }
  c.n = shallow;
  return c;
}

// Ten columns of Manhattan distances are 10,400 levels, which mlpack frees by
// recursion. A ball tree's bounds miss rows within a radius of less than 2^-53
// of their values, so the Chebyshev chain stops at 2^40. The rows of the cosine
// chain are their own directions.
const std::vector<chain> kDeep = {{MLPACKRKT_MANHATTAN, 10, -1070, 20860},
                                  {MLPACKRKT_CHEBYSHEV, 4, -1070, 4444},
                                  {MLPACKRKT_EUCLIDEAN, 4, -500, 4004},
                                  {MLPACKRKT_COSINE, 8, -500, 3792, true}};

TEST(DeepTrees, AChainFitsAnswersAndFreesFromA512KibThread) {
  for (const chain& c : kDeep) {
    SCOPED_TRACE(testing::Message() << "metric " << c.metric);
    ASSERT_GT(depth_of(c), size_t{1500});
    const matrix x = c.rows();
    answers got;
    on_threads(kSmallStack, 1, [&](size_t) { got = fit_and_answer(c, x); });
    expect_brute_force(c, x, got);
  }
}

TEST(DeepTrees, TreesAtTheShallowLimitAnswerFromSmallStacksOnManyThreads) {
  for (const chain& deep : kDeep) {
    SCOPED_TRACE(testing::Message() << "metric " << deep.metric);
    const chain c = at_the_shallow_limit(deep);
    ASSERT_EQ(depth_of(c), mlpackrkt::kShallowDepth);
    const matrix x = c.rows();
    mlpackrkt_call call = {1, {}};
    mlpackrkt_neighbors* fitted = nullptr;
    ASSERT_EQ(mlpackrkt_neighbors_fit(&call, x.data(), x.size() / c.cols(),
                                      c.cols(), c.metric, &fitted),
              0)
        << call.message;
    std::vector<answers> got(8);
    on_threads(kShallowStack, got.size(), [&](size_t i) {
      got[i].queries = queries_of(c, x);
      answer(c, fitted, got[i], 1 + i % 4);
    });
    mlpackrkt_neighbors_free(fitted);
    for (const answers& one : got)
      expect_brute_force(c, x, one);
  }
}

matrix log_densities(const matrix& x, const matrix& queries, int64_t cols,
                     int64_t kernel) {
  mlpackrkt_call call = {4, {}};
  mlpackrkt_density* fitted = nullptr;
  matrix densities(queries.size() / cols, -1);
  if (mlpackrkt_density_fit(&call, x.data(), x.size() / cols, cols, &fitted) ||
      mlpackrkt_density_log(&call, fitted, queries.data(), densities.size(),
                            kernel, 1, 0, 0, densities.data()))
    ADD_FAILURE() << call.message;
  mlpackrkt_density_free(fitted);
  return densities;
}

TEST(DeepTrees, DensityOfAChainFromA512KibThreadIsAsOnABigStack) {
  const chain c = kDeep[2];
  ASSERT_GT(depth_of(c), size_t{1500});
  const matrix x = c.rows(), queries = queries_of(c, x);
  for (const int64_t kernel :
       {MLPACKRKT_GAUSSIAN, MLPACKRKT_TOPHAT, MLPACKRKT_EPANECHNIKOV,
        MLPACKRKT_EXPONENTIAL, MLPACKRKT_LINEAR}) {
    SCOPED_TRACE(testing::Message() << "kernel " << kernel);
    matrix big, small;
    on_threads(8 * mlpackrkt::kMebibyte, 1, [&](size_t) {
      big = log_densities(x, queries, c.cols(), kernel);
    });
    on_threads(kSmallStack, 1, [&](size_t) {
      small = log_densities(x, queries, c.cols(), kernel);
    });
    EXPECT_EQ(small, big);
  }
}

}  // namespace
