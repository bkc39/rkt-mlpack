#pragma once

#include <gtest/gtest.h>
#include <pthread.h>

#include <cstddef>
#include <functional>
#include <vector>

namespace small_stack {

// What macOS gives a secondary thread.
constexpr size_t kSmallStack = 512 * 1024;

// Calls body(i) for each i below `count`, each on a thread of its own with a
// stack of `bytes`, all at once.
inline void on_threads(size_t bytes, size_t count,
                       const std::function<void(size_t)>& body) {
  struct job {
    const std::function<void(size_t)>* body;
    size_t i;
  };
  std::vector<job> jobs(count);
  std::vector<pthread_t> threads;
  pthread_attr_t attributes;
  ASSERT_EQ(pthread_attr_init(&attributes), 0);
  EXPECT_EQ(pthread_attr_setstacksize(&attributes, bytes), 0);
  for (size_t i = 0; i < count; ++i) {
    jobs[i] = {&body, i};
    pthread_t thread;
    const int status = pthread_create(
        &thread, &attributes,
        [](void* argument) -> void* {
          const job& work = *static_cast<job*>(argument);
          (*work.body)(work.i);
          return nullptr;
        },
        &jobs[i]);
    EXPECT_EQ(status, 0);
    if (status != 0)
      break;
    threads.push_back(thread);
  }
  pthread_attr_destroy(&attributes);
  for (const pthread_t thread : threads)
    pthread_join(thread, nullptr);
}

inline void on_thread(size_t bytes, const std::function<void()>& body) {
  on_threads(bytes, 1, [&](size_t) { body(); });
}

}  // namespace small_stack
