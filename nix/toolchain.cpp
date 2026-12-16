#ifdef _OPENMP
#include <omp.h>
#endif

#include <cmath>
#include <cstdlib>
#include <ensmallen.hpp>
#include <iostream>
#include <mlpack/core.hpp>
#include <mlpack/methods/kmeans.hpp>
#include <mlpack/methods/pca.hpp>
#include <mlpack/methods/random_forest.hpp>
#include <sstream>
#include <string>

namespace {

#ifdef _OPENMP
constexpr int kThreads = 4;
#endif

void check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok    " : "FAIL  ") << what << std::endl;
  if (!ok)
    std::exit(1);
}

void seed_every_thread(size_t seed) {
#pragma omp parallel
  mlpack::RandomSeed(seed);
}

arma::mat blobs(size_t per_blob) {
  arma::mat points(3, 2 * per_blob, arma::fill::randn);
  points.cols(per_blob, 2 * per_blob - 1) += 20.0;
  return points;
}

arma::mat forest_probabilities(const arma::mat& points,
                               const arma::Row<size_t>& labels, size_t seed) {
  seed_every_thread(seed);
  const mlpack::RandomForest<> forest(points, labels, 2, 25, 1);

  std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
  {
    cereal::BinaryOutputArchive archive(bytes);
    archive(cereal::make_nvp("forest", forest));
  }
  mlpack::RandomForest<> loaded;
  {
    cereal::BinaryInputArchive archive(bytes);
    archive(cereal::make_nvp("forest", loaded));
  }

  arma::Row<size_t> predictions;
  arma::mat fitted;
  arma::mat restored;
  forest.Classify(points, predictions, fitted);
  loaded.Classify(points, predictions, restored);
  check(arma::approx_equal(fitted, restored, "absdiff", 0.0),
        "a saved and loaded forest predicts the same");
  return fitted;
}

}  // namespace

int main() {
  std::cout << mlpack::util::GetVersion() << ", ensmallen "
            << ens::version::as_string() << ", Armadillo "
            << arma::arma_version::as_string() << std::endl;

#ifdef _OPENMP
  omp_set_num_threads(kThreads);
  int team = 0;
#pragma omp parallel reduction(+ : team)
  team += 1;
  check(team == kThreads, "OpenMP runs a team of four");
#endif

  arma::arma_rng::set_seed(1);
  const arma::mat points = blobs(200);

  arma::mat scores;
  arma::vec variances;
  arma::mat axes;
  mlpack::PCA<>().Apply(points, scores, variances, axes);
  const double total = arma::accu(arma::var(points, 0, 1));
  check(std::abs(arma::accu(variances) - total) < 1e-9 * total,
        "PCA keeps the total variance (BLAS and LAPACK)");
  check(arma::norm(axes * axes.t() - arma::eye(3, 3), "fro") < 1e-12,
        "PCA axes are orthonormal");

  arma::Row<size_t> clusters;
  mlpack::KMeans<>().Cluster(points, 2, clusters);
  check(arma::all(clusters.head(200) == clusters(0)) &&
            arma::all(clusters.tail(200) == 1 - clusters(0)),
        "k-means separates two blobs");

  arma::Row<size_t> labels(points.n_cols);
  for (size_t i = 0; i < labels.n_elem; ++i) {
    labels(i) = arma::accu(points.col(i)) > (i < 200 ? 0.0 : 60.0) ? 1 : 0;
  }
  const arma::mat first = forest_probabilities(points, labels, 7);
  check(arma::approx_equal(first, forest_probabilities(points, labels, 7),
                           "absdiff", 0.0),
        "one seed gives one forest");
  check(!arma::approx_equal(first, forest_probabilities(points, labels, 8),
                            "absdiff", 0.0),
        "another seed gives another forest");
  return 0;
}
