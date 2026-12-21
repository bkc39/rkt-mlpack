#pragma once

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace mlpackrkt {

// The generator of the tree being grown, shared by its column draw and its
// splits on the thread that grows it (on_stack). mlpack tries all of a node's
// columns before it grows the node's children, so one flag serves the node.
struct tree_draws {
  std::mt19937_64 generator;
  bool varied = false;  // a column tried at this node varied, or it is a leaf
};
// A function, since a thread_local variable in two files of the library does
// not link on macOS.
inline tree_draws& this_tree() {
  thread_local tree_draws draws;
  return draws;
}

// Stream 0 grows tree t, and stream 1 draws its rows.
inline void seed_tree(std::mt19937_64& generator, uint64_t seed, uint32_t tree,
                      uint32_t stream) {
  std::seed_seq mix{static_cast<uint32_t>(seed),
                    static_cast<uint32_t>(seed >> 32), tree, stream};
  generator.seed(mix);
}

// Uniform on 0 .. n - 1, without a standard distribution, so that draws repeat
// on any platform.
inline uint64_t below(std::mt19937_64& generator, uint64_t n) {
  uint64_t draw = generator();
  while (draw < (0 - n) % n)
    draw = generator();
  return draw % n;
}

// mlpack's DimensionSelectionType: columns in the order drawn, one at a time,
// until `count` have been tried and one of them varied, as scikit-learn does.
class column_draw {
 public:
  explicit column_draw(size_t count = SIZE_MAX) : count_(count) {}
  size_t Begin() {
    columns_.resize(dimensions_);
    std::iota(columns_.begin(), columns_.end(), size_t{0});
    tried_ = 0;
    this_tree().varied = false;
    return Next();
  }
  size_t Next() {
    if (tried_ == dimensions_ || (tried_ >= count_ && this_tree().varied))
      return dimensions_;
    std::swap(
        columns_[tried_],
        columns_[tried_ + below(this_tree().generator, dimensions_ - tried_)]);
    return columns_[tried_++];
  }
  size_t End() const {
    return dimensions_;
  }
  size_t& Dimensions() {
    return dimensions_;
  }

 private:
  size_t count_, dimensions_ = 0, tried_ = 0;
  std::vector<size_t> columns_;
};

}  // namespace mlpackrkt
