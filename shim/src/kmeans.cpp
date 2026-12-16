#include <algorithm>
#include <cmath>
#include <limits>
#include <mlpack/core.hpp>
#include <mlpack/methods/kmeans/elkan_kmeans.hpp>
#include <mlpack/methods/kmeans/pelleg_moore_kmeans.hpp>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "checks.hpp"
#include "guarded.hpp"
#include "mlpackrkt.h"
#include "nearest.hpp"
#include "seed.hpp"

namespace {

using mlpackrkt::borrow_rows;
using mlpackrkt::nearest;
using mlpackrkt::neighbour;
using mlpackrkt::require;
using mlpackrkt::require_finite;
using mlpackrkt::squared_distance;
using mlpackrkt::thread_count;
using mlpackrkt::threads_for;

using counts_type = arma::Col<size_t>;

// Labels each point and returns the sum of the squared distances.
double assign(const arma::mat& points, const arma::mat& centres,
              int64_t* labels, double* distances) {
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < points.n_cols; ++i) {
    const neighbour found = nearest(points.colptr(i), centres);
    labels[i] = static_cast<int64_t>(found.index);
    distances[i] = found.squared_distance;
  }
  double total = 0;
  for (size_t i = 0; i < points.n_cols; ++i)
    total += distances[i];
  return total;
}

struct assignment {
  std::vector<int64_t> labels;
  std::vector<double> distances;
  double inertia = 0;

  explicit assignment(size_t rows) : labels(rows), distances(rows) {}

  void update(const arma::mat& points, const arma::mat& centres) {
    inertia = assign(points, centres, labels.data(), distances.data());
  }
};

// mlpack's NaiveKMeans adds the threads' sums in the order they finish, so a
// run does not repeat exactly, and with a tolerance of 0 it may not stop. This
// adds the sums of chunks in order, and their number depends only on the data.
class lloyd {
 public:
  explicit lloyd(const arma::mat& points) : points_(points) {}

  void iterate(const arma::mat& centres, arma::mat& next, counts_type& counts) {
    const size_t rows = points_.n_cols;
    const size_t cols = points_.n_rows;
    const size_t chunks =
        std::clamp<size_t>(rows / (4 * centres.n_cols), 1, 64);
    sums_.set_size(cols, centres.n_cols, chunks);
    sizes_.set_size(centres.n_cols, chunks);
    // Plain pointers, since the first use of a slice allocates, and may throw.
#pragma omp parallel for schedule(dynamic)
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
      double* sums = sums_.slice_memptr(chunk);
      size_t* sizes = sizes_.colptr(chunk);
      std::fill_n(sums, sums_.n_elem_slice, 0.0);
      std::fill_n(sizes, centres.n_cols, 0);
      for (size_t i = chunk * rows / chunks; i < (chunk + 1) * rows / chunks;
           ++i) {
        const double* point = points_.colptr(i);
        const size_t label = nearest(point, centres).index;
        double* sum = sums + label * cols;
#pragma omp simd
        for (size_t col = 0; col < cols; ++col)
          sum[col] += point[col];
        ++sizes[label];
      }
    }
    next = arma::sum(sums_, 2);
    counts = arma::sum(sizes_, 1);
    for (size_t c = 0; c < centres.n_cols; ++c)
      if (counts(c) > 0)
        next.col(c) /= static_cast<double>(counts(c));
  }
  void restart() {}

 private:
  const arma::mat& points_;
  arma::cube sums_;
  arma::Mat<size_t> sizes_;
};

template <template <class, class> class Step>
class mlpack_step {
 public:
  explicit mlpack_step(const arma::mat& points) : points_(points) {
    restart();
  }

  void iterate(const arma::mat& centres, arma::mat& next, counts_type& counts) {
    step_->Iterate(centres, next, counts);
    // Pelleg-Moore assigns no point when its tree is a single leaf.
    if (arma::accu(counts) == 0)
      lloyd(points_).iterate(centres, next, counts);
  }
  // The steps keep bounds that a relocated centre breaks.
  void restart() {
    step_.emplace(points_, distance_);
  }

 private:
  const arma::mat& points_;
  mlpack::EuclideanDistance distance_;
  std::optional<Step<mlpack::EuclideanDistance, arma::mat>> step_;
};

// A Lloyd step that follows scikit-learn in giving the empty clusters, in
// order, the points farthest from their centres. A cluster that is empty even
// so, as when every point is on a centre, moves to the centre of the largest.
void step_filling_empty_clusters(const arma::mat& points,
                                 const arma::mat& centres, arma::mat& next) {
  assignment current(points.n_cols);
  current.update(points, centres);
  next.zeros(centres.n_rows, centres.n_cols);
  std::vector<size_t> sizes(centres.n_cols, 0);
  for (size_t i = 0; i < points.n_cols; ++i) {
    next.col(current.labels[i]) += points.col(i);
    ++sizes[current.labels[i]];
  }

  std::vector<size_t> empty;
  for (size_t c = 0; c < sizes.size(); ++c)
    if (sizes[c] == 0)
      empty.push_back(c);
  std::vector<size_t> farthest(points.n_cols);
  std::iota(farthest.begin(), farthest.end(), 0);
  std::partial_sort(farthest.begin(), farthest.begin() + empty.size(),
                    farthest.end(), [&](size_t a, size_t b) {
                      const double to_a = current.distances[a];
                      const double to_b = current.distances[b];
                      return to_a > to_b || (to_a == to_b && a < b);
                    });
  if (current.distances[farthest[0]] > 0) {
    for (size_t e = 0; e < empty.size(); ++e) {
      const auto point = points.col(farthest[e]);
      const int64_t donor = current.labels[farthest[e]];
      next.col(donor) -= point;
      --sizes[donor];
      next.col(empty[e]) = point;
      sizes[empty[e]] = 1;
    }
  }

  for (size_t c = 0; c < sizes.size(); ++c)
    if (sizes[c] > 0)
      next.col(c) /= static_cast<double>(sizes[c]);
  const auto largest = std::max_element(sizes.begin(), sizes.end());
  for (size_t c = 0; c < sizes.size(); ++c)
    if (sizes[c] == 0)
      next.col(c) = next.col(largest - sizes.begin());
}

template <class Step>
int64_t converge(const arma::mat& points, arma::mat& centres, int64_t max_iter,
                 double stop) {
  Step step(points);
  arma::mat next;
  counts_type counts;
  for (int64_t iteration = 1;; ++iteration) {
    step.iterate(centres, next, counts);
    if (counts.min() == 0) {
      step_filling_empty_clusters(points, centres, next);
      step.restart();
    }
    const double moved = arma::accu(arma::square(next - centres));
    centres = next;
    if (moved <= stop || iteration == max_iter)
      return iteration;
  }
}

double largest_of(const arma::mat& values) {
  return arma::abs(values).max();
}

// mlpack's steps add in an order that varies, so centres that have converged
// still move by the rounding of their sums. That grows with the points, not the
// centres, whose sums may cancel.
double rounding_of(const arma::mat& points, const arma::mat& centres) {
  const double each =
      std::numeric_limits<double>::epsilon() * largest_of(points);
  return each * each * static_cast<double>(points.n_cols * centres.n_elem);
}

int64_t converge_with(int64_t algorithm, const arma::mat& points,
                      arma::mat& centres, int64_t max_iter, double stop) {
  const double repeats = std::max(stop, rounding_of(points, centres));
  switch (algorithm) {
    case MLPACKRKT_KMEANS_LLOYD:
      return converge<lloyd>(points, centres, max_iter, stop);
    case MLPACKRKT_KMEANS_ELKAN:
      return converge<mlpack_step<mlpack::ElkanKMeans>>(points, centres,
                                                        max_iter, repeats);
    case MLPACKRKT_KMEANS_PELLEG_MOORE:
      return converge<mlpack_step<mlpack::PellegMooreKMeans>>(
          points, centres, max_iter, repeats);
    default:
      throw std::invalid_argument("algorithm: unknown code " +
                                  std::to_string(algorithm));
  }
}

size_t random_row(size_t rows) {
  const double draw = mlpack::Random() * static_cast<double>(rows);
  return std::min(static_cast<size_t>(draw), rows - 1);
}

void random_centres(const arma::mat& points, arma::mat& centres) {
  std::vector<size_t> rows(points.n_cols);
  for (size_t i = 0; i < rows.size(); ++i)
    rows[i] = i;
  for (size_t c = 0; c < centres.n_cols; ++c) {
    std::swap(rows[c], rows[c + random_row(rows.size() - c)]);
    centres.col(c) = points.col(rows[c]);
  }
}

// scikit-learn's greedy k-means++. mlpack's KMeansPlusPlusInitialization draws
// every centre after the first from the first eighth of the rows: it divides
// an element index by sizeof(double).
void plus_plus_centres(const arma::mat& points, arma::mat& centres) {
  const size_t rows = points.n_cols;
  const size_t trials =
      2 + static_cast<size_t>(std::log(static_cast<double>(centres.n_cols)));
  centres.col(0) = points.col(random_row(rows));
  arma::rowvec least(rows);
  least.fill(std::numeric_limits<double>::infinity());
  arma::mat candidates(trials, rows);
  std::vector<size_t> drawn(trials);

#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < rows; ++i)
    least(i) =
        squared_distance(points.colptr(i), centres.colptr(0), points.n_rows);

  for (size_t c = 1; c < centres.n_cols; ++c) {
    const arma::rowvec cumulative = arma::cumsum(least);
    for (size_t& row : drawn) {
      const double draw = mlpack::Random() * cumulative(rows - 1);
      const auto found =
          std::lower_bound(cumulative.begin(), cumulative.end(), draw);
      row = std::min(static_cast<size_t>(found - cumulative.begin()), rows - 1);
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < rows; ++i)
      for (size_t t = 0; t < trials; ++t)
        candidates(t, i) = std::min(
            least(i), squared_distance(points.colptr(i),
                                       points.colptr(drawn[t]), points.n_rows));
    const size_t best = arma::vec(arma::sum(candidates, 1)).index_min();
    centres.col(c) = points.col(drawn[best]);
    least = candidates.row(best);
  }
}

void start(int64_t init, const arma::mat& points, arma::mat& centres) {
  switch (init) {
    case MLPACKRKT_KMEANS_PLUS_PLUS:
      return plus_plus_centres(points, centres);
    case MLPACKRKT_KMEANS_RANDOM:
      return random_centres(points, centres);
    case MLPACKRKT_KMEANS_GIVEN:
      return;
    default:
      throw std::invalid_argument("init: unknown code " + std::to_string(init));
  }
}

// Finite, and small enough that the squared distances of `points` to any other
// values that pass have a finite sum.
void require_summable(const arma::mat& values, const arma::mat& points,
                      const char* name) {
  require_finite(values, name);
  const double widest = 2 * largest_of(values);
  require(std::isfinite(widest * widest * static_cast<double>(points.n_elem)),
          std::string(name) +
              ": the values are too large for their squared distances");
}

}  // namespace

int mlpackrkt_kmeans_fit(mlpackrkt_call* call,
                         const mlpackrkt_kmeans_options* options,
                         const double* x, double* centroids, int64_t* labels,
                         double* inertia, int64_t* n_iter) {
  return mlpackrkt::guarded(call, [&] {
    const size_t rows = static_cast<size_t>(options->rows);
    const size_t cols = static_cast<size_t>(options->cols);
    const size_t clusters = static_cast<size_t>(options->n_clusters);
    require(options->n_clusters >= 1 && clusters <= rows,
            "n-clusters: expected at most the " + std::to_string(rows) +
                " rows of X, got " + std::to_string(options->n_clusters));
    require(options->max_iter >= 1, "max-iter: expected at least 1");
    const arma::mat& points = borrow_rows(x, rows, cols).points;
    require_summable(points, points, "X");
    const bool given = options->init == MLPACKRKT_KMEANS_GIVEN;
    arma::mat centres(cols, clusters);
    if (given) {
      centres = borrow_rows(centroids, clusters, cols).points;
      require_summable(centres, points, "init");
    }

    const thread_count team(threads_for(rows * cols * clusters));
    mlpackrkt::seed_every_thread(static_cast<size_t>(options->random_state));
    const double stop =
        options->tol * arma::mean(arma::vec(arma::var(points, 1, 1)));
    double least = std::numeric_limits<double>::infinity();
    assignment found(rows);
    const int64_t runs = given ? 1 : std::max<int64_t>(options->n_init, 1);
    for (int64_t run = 0; run < runs; ++run) {
      start(options->init, points, centres);
      const int64_t iterations = converge_with(
          options->algorithm, points, centres, options->max_iter, stop);
      found.update(points, centres);
      if (run > 0 && !(found.inertia < least))
        continue;
      least = found.inertia;
      *inertia = found.inertia;
      *n_iter = iterations;
      std::copy(found.labels.begin(), found.labels.end(), labels);
      std::copy(centres.begin(), centres.end(), centroids);
    }
  });
}

int mlpackrkt_kmeans_predict(mlpackrkt_call* call, const double* x,
                             int64_t rows, int64_t cols,
                             const double* centroids, int64_t n_clusters,
                             int64_t* labels, double* inertia) {
  return mlpackrkt::guarded(call, [&] {
    const arma::mat& points = borrow_rows(x, rows, cols).points;
    const arma::mat& centres = borrow_rows(centroids, n_clusters, cols).points;
    require_summable(points, points, "X");
    require_summable(centres, points, "centroids");
    const thread_count team(threads_for(points.n_elem * centres.n_cols));
    std::vector<double> distances(points.n_cols);
    *inertia = assign(points, centres, labels, distances.data());
  });
}

int mlpackrkt_kmeans_transform(mlpackrkt_call* call, const double* x,
                               int64_t rows, int64_t cols,
                               const double* centroids, int64_t n_clusters,
                               double* distances) {
  return mlpackrkt::guarded(call, [&] {
    const arma::mat& points = borrow_rows(x, rows, cols).points;
    const arma::mat& centres = borrow_rows(centroids, n_clusters, cols).points;
    require_summable(points, points, "X");
    require_summable(centres, points, "centroids");
    const thread_count team(threads_for(points.n_elem * centres.n_cols));
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < points.n_cols; ++i)
      for (size_t c = 0; c < centres.n_cols; ++c)
        distances[i * centres.n_cols + c] = std::sqrt(squared_distance(
            points.colptr(i), centres.colptr(c), points.n_rows));
  });
}
