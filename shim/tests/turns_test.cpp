#include "turns.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include "mlpackrkt.h"

namespace {

using values = std::vector<double>;

constexpr int64_t kRows = 1000, kCols = 200;

values variance_on(int64_t threads, const values& x) {
  mlpackrkt_call call = {threads, {}};
  values components(kCols * kCols), variance(kCols), mean(kCols);
  EXPECT_EQ(mlpackrkt_pca_fit(&call, x.data(), kRows, kCols, components.data(),
                              variance.data(), mean.data()),
            0);
  return variance;
}

TEST(Turns, CallsWithDifferentThreadCountsDoNotDisturbEachOther) {
  std::mt19937 generator(1);
  std::uniform_real_distribution<> uniform;
  values x(kRows * kCols);
  for (double& value : x)
    value = uniform(generator);
  const values alone = variance_on(1, x);

  values errors(4);
  std::vector<std::thread> callers;
  for (size_t caller = 0; caller < errors.size(); ++caller)
    callers.emplace_back([&, caller] {
      for (int round = 0; round < 10; ++round) {
        const values got = variance_on(1 + caller, x);
        for (size_t i = 0; i < got.size(); ++i)
          errors[caller] =
              std::max(errors[caller], std::abs(got[i] - alone[i]));
      }
    });
  for (std::thread& caller : callers)
    caller.join();
  for (const double error : errors)
    EXPECT_LT(error, 1e-9);
}

void exit_while_a_call_waits() {
  alarm(20);
  const mlpackrkt::blas_turn running(4);
  std::thread([] { const mlpackrkt::blas_turn waiting(2); }).detach();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::exit(0);
}

TEST(TurnsDeathTest, ExitDoesNotWaitForTheCallsThatWait) {
  EXPECT_EXIT(exit_while_a_call_waits(), testing::ExitedWithCode(0), "");
}

}  // namespace
