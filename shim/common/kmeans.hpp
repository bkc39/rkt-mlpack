#pragma once

#include <armadillo>
#include <cstddef>
#include <vector>

namespace mlpackrkt {

struct kmeans_found {
  std::vector<size_t> labels;
  arma::mat centres;
};

// One run of k-means from k-means++ centres, at mlpackrkt_kmeans_fit's
// defaults. The caller seeds. The same clusters on any number of threads.
kmeans_found kmeans_clusters(const arma::mat& points, size_t clusters);

}  // namespace mlpackrkt
