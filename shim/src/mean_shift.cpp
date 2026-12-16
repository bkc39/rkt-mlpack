#include <algorithm>
#include <cmath>
#include <map>
#include <mlpack/core.hpp>
#include <numeric>
#include <string>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "nearest.hpp"
#include "radius_search.hpp"
#include "seed.hpp"

namespace {

using mlpackrkt::assign;
using mlpackrkt::borrow_rows;
using mlpackrkt::most_threads;
using mlpackrkt::radius_search;
using mlpackrkt::require;
using mlpackrkt::require_radius;
using mlpackrkt::require_summable;
using mlpackrkt::squared_distance;
using mlpackrkt::this_thread;
using mlpackrkt::thread_count;
using mlpackrkt::threads_for;

// The centre of each cell of a grid, `width` apart, that holds enough points.
// With a point per cell the points themselves are no more work.
arma::mat occupied_cells(const arma::mat& points, double width, int64_t least) {
  std::map<std::vector<double>, int64_t> cells;
  std::vector<double> cell(points.n_rows);
  for (size_t i = 0; i < points.n_cols; ++i) {
    for (size_t col = 0; col < points.n_rows; ++col)
      cell[col] = std::nearbyint(points(col, i) / width);
    ++cells[cell];
  }
  std::vector<double> centres;
  for (const auto& [place, size] : cells)
    if (size >= least)
      centres.insert(centres.end(), place.begin(), place.end());
  const size_t found = centres.size() / points.n_rows;
  require(found > 0, "min-bin-freq: no bin has " + std::to_string(least) +
                         " samples; lower it, or raise the bandwidth");
  if (found == points.n_cols)
    return points;
  return arma::mat(centres.data(), points.n_rows, found) * width;
}

struct climbs {
  // Where each climb ended, the points near it and its steps.
  arma::mat ends;
  std::vector<size_t> sizes;
  std::vector<int64_t> steps;
};

// Moves each start to the mean of the points within `radius` of it until it
// barely moves.
climbs climb(const radius_search& search, const arma::mat& starts,
             double radius, int64_t max_iter) {
  const arma::mat& points = search.points();
  climbs found = {starts, std::vector<size_t>(starts.n_cols),
                  std::vector<int64_t>(starts.n_cols)};
  // Made here, since an allocation that fails in the loop ends the process.
  arma::mat means(points.n_rows, most_threads());
#pragma omp parallel for schedule(dynamic)
  for (size_t start = 0; start < starts.n_cols; ++start) {
    double* end = found.ends.colptr(start);
    double* mean = means.colptr(this_thread());
    for (;;) {
      std::fill_n(mean, points.n_rows, 0.0);
      size_t size = 0;
      search.each_within(end, radius, [&](size_t i) {
        const double* point = points.colptr(i);
        for (size_t col = 0; col < points.n_rows; ++col)
          mean[col] += point[col];
        ++size;
        return true;
      });
      found.sizes[start] = size;
      if (size == 0)
        break;
      for (size_t col = 0; col < points.n_rows; ++col)
        mean[col] /= static_cast<double>(size);
      const double moved =
          std::sqrt(squared_distance(mean, end, points.n_rows));
      std::copy_n(mean, points.n_rows, end);
      if (moved <= 1e-3 * radius || found.steps[start] == max_iter)
        break;
      ++found.steps[start];
    }
  }
  return found;
}

// The ends in order of size, without those within `radius` of an earlier one.
// Equal sizes go by coordinate, so that the order of the starts is no matter.
std::vector<size_t> distinct(const climbs& found, double radius) {
  const arma::mat& ends = found.ends;
  std::vector<size_t> order(ends.n_cols);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (found.sizes[a] != found.sizes[b])
      return found.sizes[a] > found.sizes[b];
    return std::lexicographical_compare(ends.begin_col(b), ends.end_col(b),
                                        ends.begin_col(a), ends.end_col(a));
  });
  std::vector<size_t> kept;
  for (const size_t end : order) {
    const bool is_new =
        found.sizes[end] > 0 &&
        std::none_of(kept.begin(), kept.end(), [&](size_t other) {
          return squared_distance(ends.colptr(end), ends.colptr(other),
                                  ends.n_rows) <= radius * radius;
        });
    if (is_new)
      kept.push_back(end);
  }
  return kept;
}

}  // namespace

// mlpack's MeanShift climbs on one thread, drops the climbs that reach its
// limit and keeps the centroids in the order of the rows.
int mlpackrkt_mean_shift_fit(mlpackrkt_call* call,
                             const mlpackrkt_mean_shift_options* options,
                             const double* x, const double* seeds,
                             double* centroids, int64_t* labels,
                             int64_t* n_clusters, int64_t* n_iter) {
  return mlpackrkt::guarded(call, [&] {
    const size_t rows = static_cast<size_t>(options->rows);
    const size_t cols = static_cast<size_t>(options->cols);
    const double radius = options->bandwidth;
    require_radius(radius, "bandwidth");
    const arma::mat& points = borrow_rows(x, rows, cols).points;
    require_summable(points, points, "X");
    arma::mat starts;
    if (seeds)
      starts = borrow_rows(seeds, options->n_seeds, cols).points;
    else if (options->bin_seeding)
      starts = occupied_cells(points, radius, options->min_bin_freq);
    else
      starts = points;
    require_summable(starts, points, "seeds");

    const thread_count team(threads_for(starts.n_cols * points.n_elem));
    const climbs found =
        climb(radius_search(points), starts, radius, options->max_iter);
    const std::vector<size_t> kept = distinct(found, radius);
    require(!kept.empty(), "seeds: no sample is within the bandwidth of any");
    arma::mat centres(cols, kept.size());
    for (size_t c = 0; c < kept.size(); ++c)
      centres.col(c) = found.ends.col(kept[c]);

    std::vector<double> distances(rows);
    assign(points, centres, labels, distances.data());
    if (!options->cluster_all)
      for (size_t i = 0; i < rows; ++i)
        if (distances[i] > radius * radius)
          labels[i] = -1;
    std::copy(centres.begin(), centres.end(), centroids);
    *n_clusters = static_cast<int64_t>(kept.size());
    *n_iter = *std::max_element(found.steps.begin(), found.steps.end());
  });
}

int mlpackrkt_estimate_bandwidth(mlpackrkt_call* call, const double* x,
                                 int64_t rows, int64_t cols, int64_t n_samples,
                                 double quantile, int64_t random_state,
                                 double* bandwidth) {
  return mlpackrkt::guarded(call, [&] {
    require(quantile >= 0 && quantile <= 1, "quantile: expected from 0 to 1");
    const arma::mat& all = borrow_rows(x, rows, cols).points;
    require_summable(all, all, "X");
    arma::mat drawn;
    if (n_samples < rows) {
      mlpackrkt::seed_every_thread(static_cast<size_t>(random_state));
      const std::vector<size_t> kept = mlpackrkt::random_rows(rows, n_samples);
      drawn.set_size(cols, kept.size());
      for (size_t i = 0; i < kept.size(); ++i)
        drawn.col(i) = all.col(kept[i]);
    }
    const arma::mat& points = n_samples < rows ? drawn : all;
    const size_t neighbours = std::max<size_t>(
        static_cast<size_t>(static_cast<double>(points.n_cols) * quantile), 1);

    const thread_count team(threads_for(points.n_cols * points.n_elem));
    arma::mat distances(points.n_cols, most_threads());
    std::vector<double> farthest(points.n_cols);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < points.n_cols; ++i) {
      double* own = distances.colptr(this_thread());
      for (size_t j = 0; j < points.n_cols; ++j)
        own[j] =
            squared_distance(points.colptr(i), points.colptr(j), points.n_rows);
      std::nth_element(own, own + neighbours - 1, own + points.n_cols);
      farthest[i] = std::sqrt(own[neighbours - 1]);
    }
    *bandwidth = std::accumulate(farthest.begin(), farthest.end(), 0.0) /
                 static_cast<double>(points.n_cols);
  });
}
