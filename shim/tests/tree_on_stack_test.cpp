#include "tree_on_stack.hpp"

#include <gtest/gtest.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "guarded.hpp"
#include "threads.hpp"

namespace {

using mlpackrkt::kShallowDepth;
using mlpackrkt::tree_on_stack;

// Made and freed without recursion.
class chain_tree {
 public:
  chain_tree() = default;
  explicit chain_tree(size_t levels) : below_(levels - 1) {
    for (size_t level = 0; level + 1 < below_.size(); ++level)
      below_[level].next_ = &below_[level + 1];
    next_ = below_.empty() ? nullptr : below_.data();
  }
  chain_tree(const chain_tree&) = delete;
  chain_tree& operator=(const chain_tree&) = delete;

  size_t NumChildren() const {
    return next_ ? 1 : 0;
  }
  const chain_tree& Child(size_t) const {
    return *next_;
  }

 private:
  std::vector<chain_tree> below_;
  const chain_tree* next_ = nullptr;
};

struct seen {
  std::mutex lock;
  std::set<std::thread::id> threads;
  std::vector<std::pair<size_t, size_t>> blocks;
  std::atomic<int> entered{0};

  // Waits, for a few seconds at most, until `together` blocks have begun, so
  // that a team of that many threads each takes one.
  void enter(size_t first, size_t last, int together) {
    {
      const std::lock_guard<std::mutex> hold(lock);
      threads.insert(std::this_thread::get_id());
      blocks.emplace_back(first, last);
    }
    ++entered;
    const auto until =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (entered < together && std::chrono::steady_clock::now() < until)
      std::this_thread::yield();
  }

  void expect_each_item_once(size_t count, size_t size) {
    std::sort(blocks.begin(), blocks.end());
    std::vector<std::pair<size_t, size_t>> want;
    for (size_t first = 0; first < count; first += size)
      want.emplace_back(first, std::min(first + size, count));
    EXPECT_EQ(blocks, want);
  }
};

std::atomic<int> exited{0};

struct exit_count {
  bool counted = false;
  ~exit_count() {
    if (counted)
      ++exited;
  }
};

thread_local exit_count this_thread_exit;

TEST(TreeOnStack, ADeepTreesBlocksRunOnATeamOfItsOwn) {
  const mlpackrkt::thread_count team(4);
  const int threads = mlpackrkt::most_threads();
  const tree_on_stack<chain_tree> deep(kShallowDepth + 1, kShallowDepth + 1);
  for (const size_t count : {size_t{100}, size_t{2}}) {
    SCOPED_TRACE(testing::Message() << count << " blocks");
    const int together = std::min<int>(threads, count);
    seen got;
    deep.for_blocks(count, 1, [&](size_t first, size_t last) {
      got.enter(first, last, together);
    });
    EXPECT_EQ(got.threads.size(), size_t(together));
    EXPECT_EQ(got.threads.count(std::this_thread::get_id()), 0u);
    got.expect_each_item_once(count, 1);
  }
}

TEST(TreeOnStack, AShallowTreesBlocksRunOnTheCallersTeam) {
  const mlpackrkt::thread_count team(4);
  const int threads = mlpackrkt::most_threads();
  const tree_on_stack<chain_tree> shallow(kShallowDepth, kShallowDepth);
  seen got;
  shallow.for_blocks(100, 3, [&](size_t first, size_t last) {
    got.enter(first, last, threads);
  });
  EXPECT_EQ(got.threads.size(), size_t(threads));
  EXPECT_EQ(got.threads.count(std::this_thread::get_id()), 1u);
  got.expect_each_item_once(100, 3);
}

TEST(TreeOnStack, AFailingBlockReachesTheCallerOnceAfterEveryThreadEnds) {
  const mlpackrkt::thread_count team(4);
  const int threads = mlpackrkt::most_threads();
  const tree_on_stack<chain_tree> deep(kShallowDepth + 1, kShallowDepth + 1);
  exited = 0;
  seen got;
  int caught = 0;
  try {
    deep.for_blocks(100, 1, [&](size_t first, size_t last) {
      this_thread_exit.counted = true;
      got.enter(first, last, threads);
      if (first % 10 == 3)
        throw std::runtime_error("block " + std::to_string(first));
    });
  } catch (const std::runtime_error& e) {
    ++caught;
    EXPECT_EQ(std::string(e.what()).rfind("block ", 0), 0u);
  }
  EXPECT_EQ(caught, 1);
  const std::lock_guard<std::mutex> hold(got.lock);
  EXPECT_EQ(got.threads.size(), size_t(threads));
  EXPECT_EQ(exited, int(got.threads.size()));
}

TEST(TreeOnStack,
     AShallowTreesFailingBlockReachesTheCallerOnceAfterEveryBlock) {
  const mlpackrkt::thread_count team(4);
  const int threads = mlpackrkt::most_threads();
  const tree_on_stack<chain_tree> shallow(kShallowDepth, kShallowDepth);
  struct leave {
    std::atomic<int>& left;
    ~leave() {
      ++left;
    }
  };
  std::atomic<int> left{0};
  seen got;
  int caught = 0;
  try {
    shallow.for_blocks(100, 1, [&](size_t first, size_t last) {
      const leave leaving{left};
      got.enter(first, last, threads);
      if (first % 10 == 3)
        throw std::runtime_error("block " + std::to_string(first));
    });
  } catch (const std::runtime_error& e) {
    ++caught;
    EXPECT_EQ(left, got.entered);
    EXPECT_EQ(std::string(e.what()).rfind("block ", 0), 0u);
  }
  EXPECT_EQ(caught, 1);
  EXPECT_EQ(got.threads.size(), size_t(threads));
  seen later;
  shallow.for_blocks(100, 3, [&](size_t first, size_t last) {
    later.enter(first, last, threads);
  });
  later.expect_each_item_once(100, 3);
}

int starts = 0;

int start_the_first(pthread_t* thread, const pthread_attr_t* attributes,
                    void* (*run)(void*), void* argument) {
  return starts++ == 0 ? pthread_create(thread, attributes, run, argument)
                       : EAGAIN;
}

TEST(TreeOnStack, ATeamThatStartsInPartRunsOnTheThreadsItHas) {
  starts = 0;
  std::atomic<int> ran{0};
  mlpackrkt::on_stacks(
      mlpackrkt::kMebibyte, 4, [&] { ++ran; }, start_the_first);
  EXPECT_EQ(starts, 2);
  EXPECT_EQ(ran, 1);
}

TEST(TreeOnStack, NoTeamStartsOnStacksLargerThanMemory) {
  std::atomic<int> ran{0};
  EXPECT_THROW(mlpackrkt::on_stacks(size_t{1} << 62, 4, [&] { ++ran; }),
               std::bad_alloc);
  EXPECT_EQ(ran, 0);
}

}  // namespace
