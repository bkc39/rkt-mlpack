#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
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
  labels_type labels;
  labels_type children;
  matrix distances;
  int status = -1;
};

fit run(const matrix& x, int64_t cols, int64_t n_clusters,
        double threshold = 0) {
  fit result;
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  result.labels.assign(rows, -2);
  result.children.assign(2 * (rows - 1), -2);
  result.distances.assign(rows - 1, NAN);
  result.status = mlpackrkt_single_linkage_fit(
      &result.call, x.data(), rows, cols, n_clusters, threshold,
      result.labels.data(), result.children.data(), result.distances.data());
  return result;
}

std::string refusal(const matrix& x, int64_t cols, int64_t n_clusters) {
  const fit result = run(x, cols, n_clusters);
  EXPECT_EQ(result.status, 1);
  return result.call.message;
}

double distance(const matrix& x, int64_t cols, int64_t a, int64_t b) {
  double total = 0;
  for (int64_t col = 0; col < cols; ++col) {
    const double gap = x[a * cols + col] - x[b * cols + col];
    total += gap * gap;
  }
  return std::sqrt(total);
}

// The merge distances, by Prim's algorithm.
matrix heights(const matrix& x, int64_t cols) {
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  matrix nearest(rows, std::numeric_limits<double>::infinity());
  std::vector<bool> reached(rows);
  matrix found;
  int64_t at = 0;
  for (int64_t step = 1; step < rows; ++step) {
    reached[at] = true;
    int64_t next = -1;
    for (int64_t row = 0; row < rows; ++row) {
      if (reached[row])
        continue;
      nearest[row] = std::min(nearest[row], distance(x, cols, at, row));
      if (next < 0 || nearest[row] < nearest[next])
        next = row;
    }
    found.push_back(nearest[next]);
    at = next;
  }
  std::sort(found.begin(), found.end());
  return found;
}

// The samples that a path of steps shorter than `threshold` joins.
std::set<std::set<int64_t>> joined_within(const matrix& x, int64_t cols,
                                          double threshold) {
  const int64_t rows = static_cast<int64_t>(x.size()) / cols;
  std::set<std::set<int64_t>> groups;
  std::vector<bool> seen(rows);
  for (int64_t first = 0; first < rows; ++first) {
    if (seen[first])
      continue;
    seen[first] = true;
    std::set<int64_t> group;
    labels_type reached = {first};
    while (!reached.empty()) {
      const int64_t a = reached.back();
      reached.pop_back();
      group.insert(a);
      for (int64_t b = 0; b < rows; ++b) {
        if (!seen[b] && distance(x, cols, a, b) < threshold) {
          seen[b] = true;
          reached.push_back(b);
        }
      }
    }
    groups.insert(group);
  }
  return groups;
}

std::set<std::set<int64_t>> groups_of(const labels_type& labels) {
  std::map<int64_t, std::set<int64_t>> groups;
  for (size_t row = 0; row < labels.size(); ++row)
    groups[labels[row]].insert(static_cast<int64_t>(row));
  std::set<std::set<int64_t>> found;
  for (const auto& [label, group] : groups)
    found.insert(group);
  return found;
}

TEST(SingleLinkageFit, MergesTheClosestClusters) {
  const fit result = run({0, 1, 3, 7, 15}, 1, 3);
  ASSERT_EQ(result.status, 0) << result.call.message;
  EXPECT_EQ(result.children, (labels_type{0, 1, 2, 5, 3, 6, 4, 7}));
  EXPECT_EQ(result.distances, (matrix{1, 2, 4, 8}));
  EXPECT_EQ(result.labels, (labels_type{0, 0, 0, 2, 1}));
  EXPECT_EQ(run({0, 1, 3, 7, 15}, 1, 5).labels, (labels_type{4, 3, 2, 1, 0}));
  EXPECT_EQ(run({0, 1, 3, 7, 15}, 1, 1).labels, labels_type(5, 0));
}

TEST(SingleLinkageFit, CutsBelowTheThreshold) {
  const matrix x = {0, 1, 3, 7, 15};
  EXPECT_EQ(run(x, 1, 0, 0).labels, (labels_type{4, 3, 2, 1, 0}));
  EXPECT_EQ(run(x, 1, 0, 4).labels, run(x, 1, 3).labels);
  EXPECT_EQ(run(x, 1, 0, 4.5).labels, run(x, 1, 2).labels);
  EXPECT_EQ(run(x, 1, 0, 100).labels, labels_type(5, 0));
}

TEST(SingleLinkageFit, MatchesTheDefinition) {
  std::mt19937_64 generator(1);
  std::normal_distribution<double> normal(0, 8);
  for (const int64_t rows : {2, 3, 40, 400}) {
    for (const int64_t cols : {1, 2, 6}) {
      // Whole numbers make equal distances, and tenths make distances that only
      // rounding keeps apart.
      for (const double per_unit : {0.0, 1.0, 10.0}) {
        matrix x(rows * cols);
        for (double& value : x) {
          value = normal(generator) / 4;
          if (per_unit > 0)
            value = std::round(value * per_unit) / per_unit;
        }
        const matrix expected = heights(x, cols);
        const fit all = run(x, cols, 1);
        ASSERT_EQ(all.status, 0) << all.call.message;
        ASSERT_EQ(all.distances, expected);
        labels_type nodes = all.children;
        std::sort(nodes.begin(), nodes.end());
        labels_type each(2 * rows - 2);
        std::iota(each.begin(), each.end(), 0);
        ASSERT_EQ(nodes, each);
        for (const double part : {0.2, 0.5, 0.9}) {
          const double threshold =
              expected[static_cast<size_t>(part * expected.size())];
          ASSERT_EQ(groups_of(run(x, cols, 0, threshold).labels),
                    joined_within(x, cols, threshold))
              << rows << "x" << cols << " at " << threshold;
        }
      }
    }
  }
}

TEST(SingleLinkageFit, JoinsEqualRowsFirst) {
  const fit result = run({5, 2, 5, 2, 5}, 1, 2);
  ASSERT_EQ(result.status, 0) << result.call.message;
  EXPECT_EQ(result.distances, (matrix{0, 0, 0, 3}));
  EXPECT_EQ(groups_of(result.labels),
            (std::set<std::set<int64_t>>{{0, 2, 4}, {1, 3}}));
  EXPECT_EQ(run(matrix(1000, 3.5), 2, 1).distances, matrix(499, 0));
}

// Each row is half its length from the row before it in its column, and the
// first rows of the columns are the nearest between columns.
matrix chain_heights(const chains::chain& c) {
  const double least = std::ldexp(1.0, c.first_power);
  matrix found;
  for (int64_t row = 1; row < c.count; ++row) {
    const double gap = std::ldexp(least, static_cast<int>(row / c.cols) - 1);
    // Squared and rooted as the library does it: the smallest gaps underflow
    // to 0.
    found.push_back(row < c.cols ? std::sqrt(2 * least * least)
                                 : std::sqrt(gap * gap));
  }
  std::sort(found.begin(), found.end());
  return found;
}

TEST(SingleLinkageFit, AChainFromA512KibThreadJoinsAlongItsColumns) {
  for (const chains::chain& c : chains::kDeep) {
    SCOPED_TRACE(testing::Message() << c);
    ASSERT_TRUE(chains::is_deep(c));
    const matrix x = c.rows();
    fit result;
    small_stack::on_thread(small_stack::kSmallStack,
                           [&] { result = run(x, c.cols, 0, chains::kReach); });
    ASSERT_EQ(result.status, 0) << result.call.message;
    EXPECT_EQ(result.distances, chain_heights(c));
    std::set<std::set<int64_t>> groups;
    std::set<int64_t> joined;
    for (int64_t row = 0; row < c.count; ++row) {
      if (row < c.rows_below_1())
        joined.insert(row);
      else
        groups.insert({row});
    }
    groups.insert(joined);
    EXPECT_EQ(groups_of(result.labels), groups);
  }
}

TEST(SingleLinkageFit, RefusesBadInput) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(refusal({1}, 1, 1), "X: expected at least 2 rows, got 1");
  EXPECT_EQ(refusal({1, 2}, 1, 3),
            "n-clusters: expected at most the 2 rows of X, got 3");
  EXPECT_EQ(refusal({1, nan}, 1, 1),
            "X: expected finite values, got +nan.0 at row 1, column 0");
  EXPECT_EQ(refusal({1, 1e200}, 1, 1),
            "X: the values are too large for their squared distances");
}

}  // namespace
