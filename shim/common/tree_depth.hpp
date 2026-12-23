#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "big_stack.hpp"

namespace mlpackrkt {

// The deepest tree searched on the caller's thread. A level of a range search,
// the dearest of mlpack's searches, takes 512 bytes: 128 KiB at this depth, a
// quarter of the 512 KiB that macOS gives a secondary thread.
constexpr size_t kShallowDepth = 256;

// The levels of an mlpack tree, counted without recursion.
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

// An mlpack tree, which mlpack builds, searches and frees by recursion, once a
// level, and which is as deep as its rows on a chain of powers of two. It is
// built on a stack for its rows, and searched and freed on the caller's thread
// only when it is shallow.
template <class Tree>
class tree_on_stack {
 public:
  template <class... Arguments>
  explicit tree_on_stack(size_t rows, Arguments&&... arguments) {
    on_stack(stack_for(0, 1, rows), [&] {
      auto built =
          std::make_unique<Tree>(std::forward<Arguments>(arguments)...);
      const size_t depth = tree_depth(*built);
      stack_ = depth > kShallowDepth ? stack_for(0, 1, depth) : 0;
      tree_ = std::move(built);
    });
  }

  // A deep tree with no thread to free it on is left rather than freed here.
  ~tree_on_stack() {
    if (stack_ == 0)
      return;
    try {
      on_stack(stack_, [&] { tree_.reset(); });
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

  // Calls body here, or for a deep tree on one thread with a stack for it.
  template <class Body>
  void search(Body&& body) const {
    if (stack_ == 0)
      body();
    else
      on_stack(stack_, body);
  }

 private:
  std::unique_ptr<Tree> tree_;
  size_t stack_ = 0;
};

}  // namespace mlpackrkt
