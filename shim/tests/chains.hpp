#pragma once

#include <cmath>
#include <cstdint>
#include <mlpack/core.hpp>
#include <ostream>
#include <vector>

#include "big_stack.hpp"
#include "tree_on_stack.hpp"

namespace chains {

using matrix = std::vector<double>;

// Powers of two, a column each in turn. Each split of mlpack's trees takes off
// a row or two.
struct chain {
  int64_t count;
  int64_t cols;
  int first_power;

  matrix rows() const {
    matrix x(count * cols, 0.0);
    for (int64_t row = 0; row < count; ++row)
      x[row * cols + row % cols] =
          std::ldexp(1.0, first_power + static_cast<int>(row / cols));
    return x;
  }

  int64_t rows_below_1() const {
    return -first_power * cols;
  }
};

inline std::ostream& operator<<(std::ostream& out, const chain& c) {
  return out << c.count << "x" << c.cols;
}

// Joins the rows below 1, and no others.
constexpr double kReach = 0.4;

template <class Tree>
size_t depth_of(const matrix& x, int64_t cols) {
  const arma::mat points(x.data(), cols, x.size() / cols);
  size_t depth = 0;
  mlpackrkt::on_stack(mlpackrkt::stack_for(0, 1, points.n_cols),
                      [&] { depth = mlpackrkt::tree_depth(Tree(points)); });
  return depth;
}

inline size_t depth_of(const chain& c) {
  return depth_of<mlpack::KDTree<mlpack::EuclideanDistance,
                                 mlpack::EmptyStatistic, arma::mat>>(c.rows(),
                                                                     c.cols);
}

inline bool is_deep(const chain& c) {
  return depth_of(c) > 2 * mlpackrkt::kShallowDepth;
}

constexpr chain kFourColumns = {4004, 4, -500};
const std::vector<chain> kDeep = {{1400, 1, -900}, kFourColumns};

}  // namespace chains
