#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace mlpackrkt {

// mlpack's DimensionSelectionType: `count` of the columns, in increasing order,
// for each node. Without MultipleRandomDimensionSelect's thread generator and
// standard distribution, the draws repeat on any thread and platform.
class column_draw {
 public:
  column_draw(size_t count = SIZE_MAX, uint64_t seed = 0, uint32_t tree = 0)
      : count_(count) {
    std::seed_seq mix{static_cast<uint32_t>(seed),
                      static_cast<uint32_t>(seed >> 32), tree};
    generator_.seed(mix);
  }
  size_t Begin() {
    columns_.resize(dimensions_);
    std::iota(columns_.begin(), columns_.end(), size_t{0});
    for (size_t i = 0; i < count_ && count_ < dimensions_; ++i) {
      const uint64_t n = dimensions_ - i;
      uint64_t draw = generator_();
      while (draw < (0 - n) % n)  // below 2^64 mod n, it would not be uniform
        draw = generator_();
      std::swap(columns_[i], columns_[i + draw % n]);
    }
    columns_.resize(std::min(count_, dimensions_));
    std::sort(columns_.begin(), columns_.end());
    next_ = 0;
    return Next();
  }
  size_t Next() {
    return next_ < columns_.size() ? columns_[next_++] : dimensions_;
  }
  size_t End() const {
    return dimensions_;
  }
  size_t& Dimensions() {
    return dimensions_;
  }

 private:
  size_t count_, dimensions_ = 0, next_ = 0;
  std::vector<size_t> columns_;
  std::mt19937_64 generator_;
};

}  // namespace mlpackrkt
