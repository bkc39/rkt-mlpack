#include <gtest/gtest.h>
#include <omp.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "seed.hpp"

namespace {

mlpackrkt_call call_on(int64_t threads) {
  mlpackrkt_call call;
  call.threads = threads;
  std::memset(call.message, 'x', sizeof call.message);
  return call;
}

template <class Body>
std::string refusal(Body&& body) {
  mlpackrkt_call call = call_on(1);
  EXPECT_EQ(mlpackrkt::guarded(&call, body), 1);
  return call.message;
}

std::string refusal_of(std::vector<double> values, size_t rows, size_t cols) {
  return refusal([&] {
    mlpackrkt::require_finite(mlpackrkt::borrow_rows(values.data(), rows, cols),
                              "X");
  });
}

TEST(Versions, NameTheHeaderAndMlpack) {
  EXPECT_EQ(mlpackrkt_abi_version(), MLPACKRKT_ABI_VERSION);
  EXPECT_STREQ(mlpackrkt_mlpack_version(), "4.8.0");
  EXPECT_GE(mlpackrkt_default_threads(), 1);
}

TEST(Guarded, ReturnsZeroWhenTheBodyReturns) {
  mlpackrkt_call call = call_on(1);
  EXPECT_EQ(mlpackrkt::guarded(&call, [] {}), 0);
}

TEST(Guarded, TurnsEveryExceptionIntoAMessage) {
  EXPECT_EQ(refusal([] { throw std::runtime_error("no fit"); }), "no fit");
  EXPECT_EQ(refusal([] { throw std::bad_alloc(); }), "out of memory");
  EXPECT_EQ(refusal([] { throw 3; }), "unknown C++ exception");
}

TEST(Guarded, CutsALongMessageAtTheBuffer) {
  const std::string text =
      refusal([] { throw std::runtime_error(std::string(5000, 'a')); });
  EXPECT_EQ(text, std::string(MLPACKRKT_MESSAGE_SIZE - 1, 'a'));
}

TEST(Guarded, RunsTheBodyOnTheCallsThreadsAndRestoresTheCount) {
  const int before = omp_get_max_threads();
  mlpackrkt_call call = call_on(3);
  int inside = 0;
  mlpackrkt::guarded(&call, [&] {
#pragma omp parallel reduction(+ : inside)
    inside += 1;
  });
  EXPECT_EQ(inside, 3);
  EXPECT_EQ(omp_get_max_threads(), before);
  mlpackrkt::guarded(&call, [] { throw std::runtime_error("no fit"); });
  EXPECT_EQ(omp_get_max_threads(), before);
}

TEST(BorrowRows, ReadsRacketsRowsAsColumnsWithoutACopy) {
  const std::vector<double> values = {1, 2, 3, 4, 5, 6};
  const arma::mat points = mlpackrkt::borrow_rows(values.data(), 2, 3);
  EXPECT_EQ(points.memptr(), values.data());
  EXPECT_EQ(points.n_cols, 2u);
  EXPECT_EQ(points(0, 1), 4);
}

TEST(RequireFinite, NamesTheFirstBadEntry) {
  const double inf = std::numeric_limits<double>::infinity();
  EXPECT_EQ(refusal_of({0, 1, 2, NAN, 4, inf}, 3, 2),
            "X: expected finite values, got +nan.0 at row 1, column 1");
  EXPECT_EQ(refusal_of({0, 1, inf, 3, 4, 5}, 2, 3),
            "X: expected finite values, got +inf.0 at row 0, column 2");
  EXPECT_EQ(refusal_of({-inf}, 1, 1),
            "X: expected finite values, got -inf.0 at row 0, column 0");
  const std::vector<double> finite = {0, -1, 1e308, 5e-324};
  EXPECT_NO_THROW(mlpackrkt::require_finite(
      mlpackrkt::borrow_rows(finite.data(), 2, 2), "X"));
}

using Draws = std::vector<double>;

Draws draws() {
  return {mlpack::Random(), mlpack::RandNormal(), arma::randu(), arma::randn()};
}

TEST(SeedEveryThread, StartsTheSameStreamsWhateverWasDrawnBefore) {
  mlpackrkt::seed_every_thread(7);
  const Draws first = draws();
  mlpackrkt::seed_every_thread(7);
  EXPECT_EQ(draws(), first);
  mlpackrkt::seed_every_thread(8);
  EXPECT_NE(draws(), first);
}

TEST(SeedEveryThread, DoesNotDependOnTheThreadsEarlierPosition) {
  constexpr int kThreads = 4;
  std::vector<Draws> seen(kThreads);
#pragma omp parallel num_threads(kThreads)
  {
    mlpack::Random();
#pragma omp barrier
#pragma omp critical
    {
      omp_set_num_threads(1);
      mlpackrkt::seed_every_thread(7);
      seen[omp_get_thread_num()] = draws();
    }
  }
  for (const Draws& one : seen)
    EXPECT_EQ(one, seen.front());
}

TEST(SeedEveryThread, GivesEachThreadOfATeamItsOwnStream) {
  constexpr int kThreads = 4;
  const auto team_draws = [] {
    std::vector<double> seen(kThreads);
    omp_set_num_threads(kThreads);
    mlpackrkt::seed_every_thread(7);
#pragma omp parallel
    seen[omp_get_thread_num()] = mlpack::Random();
    return seen;
  };
  const std::vector<double> first = team_draws();
  EXPECT_EQ(team_draws(), first);
  for (int i = 1; i < kThreads; ++i)
    EXPECT_NE(first[i], first[0]);
}

}  // namespace
