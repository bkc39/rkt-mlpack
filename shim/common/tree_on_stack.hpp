#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "big_stack.hpp"
#include "blocks.hpp"

namespace mlpackrkt {

// A level of a range search takes 512 bytes from GCC -O2 on x86-64: 128 KiB at
// this depth, a quarter of macOS's 512 KiB.
constexpr size_t kShallowDepth = 256;

template <class Tree>
size_t tree_depth(const Tree& root) {
  size_t deepest = 0;
  std::vector<std::pair<const Tree*, size_t>> pending = {{&root, 1}};
  while (!pending.empty()) {
    const auto [node, depth] = pending.back();
    pending.pop_back();
    deepest = std::max(deepest, depth);
    for (size_t child = 0; child < node->NumChildren(); ++child)
      pending.emplace_back(&node->Child(child), depth + 1);
  }
  return deepest;
}

// Built on a stack for its rows, and searched and freed on the caller's thread
// only when shallow.
template <class Tree>
class tree_on_stack {
 public:
  template <class... Arguments>
  explicit tree_on_stack(size_t rows, Arguments&&... arguments) {
    on_stack(stack_for(0, 1, rows), [&] {
      auto built =
          std::make_unique<Tree>(std::forward<Arguments>(arguments)...);
      const size_t depth = tree_depth(*built);
      deep_stack_ = depth > kShallowDepth ? stack_for(0, 1, depth) : 0;
      tree_ = std::move(built);
    });
  }

  // Leaks a deep tree when no thread starts, rather than free it here.
  ~tree_on_stack() {
    if (deep_stack_ == 0)
      return;
    try {
      on_stack(deep_stack_, [&] { tree_.reset(); });
    } catch (...) {
      static_cast<void>(tree_.release());
    }
  }

  tree_on_stack(const tree_on_stack&) = delete;
  tree_on_stack& operator=(const tree_on_stack&) = delete;

  const Tree& operator*() const {
    return *tree_;
  }
  const Tree* operator->() const {
    return tree_.get();
  }

  // As mlpackrkt::for_blocks, and for a deep tree on as many threads of its
  // own, which take the blocks in turn.
  template <class Body>
  void for_blocks(size_t count, size_t size, Body&& body) const {
    if (deep_stack_ == 0)
      return mlpackrkt::for_blocks(count, size, body);
    const size_t blocks = (count + size - 1) / size;
    if (blocks == 0)
      return;
    std::atomic<size_t> next{0};
    const auto threads = std::min<size_t>(most_threads(), blocks);
    on_stacks(deep_stack_, static_cast<int>(threads), [&] {
      try {
        for (size_t block = next++; block < blocks; block = next++) {
          const size_t first = block * size;
          body(first, std::min(first + size, count));
        }
      } catch (...) {
        next = blocks;
        throw;
      }
    });
  }

 private:
  std::unique_ptr<Tree> tree_;
  size_t deep_stack_ = 0;
};

}  // namespace mlpackrkt
