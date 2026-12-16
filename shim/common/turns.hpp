#pragma once

#include <condition_variable>
#include <mutex>

#include "threads.hpp"

namespace mlpackrkt {

// OpenBLAS has one thread count and one set of buffers for the process. A call
// that asks for another count replaces buffers that a running call still uses,
// and both can return wrong numbers. So calls with different counts take turns.
// A call with one thread uses none of these, and never waits.
class blas_turn {
 public:
  explicit blas_turn(int threads) : waits_(threads > 1) {
    if (!waits_)
      return;
    // Whoever waits for another count holds the door, so that calls with the
    // running count cannot keep it waiting for ever.
    const std::lock_guard<std::mutex> door(running().door);
    std::unique_lock<std::mutex> lock(running().lock);
    running().done.wait(lock, [&] {
      return running().calls == 0 || running().threads == threads;
    });
    // Otherwise OpenBLAS would replace the buffers when it is next used, and
    // two calls that do so at once can free the same one.
    if (running().threads != threads)
      set_blas_threads(threads);
    running().threads = threads;
    ++running().calls;
  }
  ~blas_turn() {
    if (!waits_)
      return;
    const std::lock_guard<std::mutex> lock(running().lock);
    if (--running().calls == 0)
      running().done.notify_one();
  }
  blas_turn(const blas_turn&) = delete;
  blas_turn& operator=(const blas_turn&) = delete;

 private:
  struct state {
    std::mutex door, lock;
    std::condition_variable done;
    int calls = 0, threads = 0;
  };
  // Never destroyed: a process that exits would wait for whoever waits here.
  static state& running() {
    static state& shared = *new state;
    return shared;
  }

  const bool waits_;
};

}  // namespace mlpackrkt
