#ifndef MLPACKRKT_H
#define MLPACKRKT_H

#include <stdint.h>

#define MLPACKRKT_API __attribute__((visibility("default")))

// mlpack/core/private/native.rkt holds the same two numbers and the layout of
// mlpackrkt_call. Raise the version with any change to an existing entry.
#define MLPACKRKT_ABI_VERSION 1
#define MLPACKRKT_MESSAGE_SIZE 1024

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlpackrkt_call {
  int64_t threads;
  char message[MLPACKRKT_MESSAGE_SIZE];
} mlpackrkt_call;

MLPACKRKT_API int64_t mlpackrkt_abi_version(void);
MLPACKRKT_API int64_t mlpackrkt_default_threads(void);
MLPACKRKT_API const char* mlpackrkt_mlpack_version(void);

// The number of threads the call runs on, which the tests compare with the
// number it asks for.
MLPACKRKT_API int mlpackrkt_team_size(mlpackrkt_call* call, int64_t* size);

enum {
  MLPACKRKT_KMEANS_PLUS_PLUS = 0,
  MLPACKRKT_KMEANS_RANDOM = 1,
  MLPACKRKT_KMEANS_GIVEN = 2
};

enum {
  MLPACKRKT_KMEANS_LLOYD = 0,
  MLPACKRKT_KMEANS_ELKAN = 1,
  MLPACKRKT_KMEANS_PELLEG_MOORE = 2
};

typedef struct mlpackrkt_kmeans_options {
  int64_t rows;
  int64_t cols;
  int64_t n_clusters;
  int64_t init;
  int64_t n_init;
  int64_t max_iter;
  int64_t algorithm;
  int64_t random_state;
  double tol;
} mlpackrkt_kmeans_options;

// Matrices are row-major. `centroids` is also read when `init` is GIVEN.
MLPACKRKT_API int mlpackrkt_kmeans_fit(mlpackrkt_call* call,
                                       const mlpackrkt_kmeans_options* options,
                                       const double* x, double* centroids,
                                       int64_t* labels, double* inertia,
                                       int64_t* n_iter);
MLPACKRKT_API int mlpackrkt_kmeans_predict(mlpackrkt_call* call,
                                           const double* x, int64_t rows,
                                           int64_t cols,
                                           const double* centroids,
                                           int64_t n_clusters, int64_t* labels,
                                           double* inertia);
MLPACKRKT_API int mlpackrkt_kmeans_transform(
    mlpackrkt_call* call, const double* x, int64_t rows, int64_t cols,
    const double* centroids, int64_t n_clusters, double* distances);

typedef struct mlpackrkt_dbscan_options {
  int64_t rows;
  int64_t cols;
  int64_t min_samples;
  double eps;
} mlpackrkt_dbscan_options;

// `sample_weight` may be null. `core` has room for every row, and the first
// `n_core` elements are written.
MLPACKRKT_API int mlpackrkt_dbscan_fit(mlpackrkt_call* call,
                                       const mlpackrkt_dbscan_options* options,
                                       const double* x,
                                       const double* sample_weight,
                                       int64_t* labels, int64_t* core,
                                       int64_t* n_core);

typedef struct mlpackrkt_mean_shift_options {
  int64_t rows;
  int64_t cols;
  int64_t n_seeds;
  int64_t bin_seeding;
  int64_t min_bin_freq;
  int64_t cluster_all;
  int64_t max_iter;
  double bandwidth;
} mlpackrkt_mean_shift_options;

// `seeds` may be null, and `n_seeds` is then ignored. `centroids` has room for
// a centroid per seed, or per row of `x` without `seeds`, and the first
// `n_clusters` are written.
MLPACKRKT_API int mlpackrkt_mean_shift_fit(
    mlpackrkt_call* call, const mlpackrkt_mean_shift_options* options,
    const double* x, const double* seeds, double* centroids, int64_t* labels,
    int64_t* n_clusters, int64_t* n_iter);

// The mean over the rows of the distance to the `neighbours`th nearest of
// them, each row being its own first. With `n_samples` below `rows`, only that
// many random rows take part.
MLPACKRKT_API int mlpackrkt_estimate_bandwidth(mlpackrkt_call* call,
                                               const double* x, int64_t rows,
                                               int64_t cols, int64_t n_samples,
                                               double quantile,
                                               int64_t random_state,
                                               double* bandwidth);

// Cuts into `n_clusters` clusters, or where it is 0, at `threshold`. `children`
// is (rows - 1) x 2 and `distances` has rows - 1 elements.
MLPACKRKT_API int mlpackrkt_single_linkage_fit(
    mlpackrkt_call* call, const double* x, int64_t rows, int64_t cols,
    int64_t n_clusters, double threshold, int64_t* labels, int64_t* children,
    double* distances);

// Each scaler writes one element per column. The standard scaler's `scale` may
// be null. The transforms are the two entries after them.
MLPACKRKT_API int mlpackrkt_standard_scaler_fit(mlpackrkt_call* call,
                                                const double* x, int64_t rows,
                                                int64_t cols, double* mean,
                                                double* scale);
MLPACKRKT_API int mlpackrkt_min_max_scaler_fit(mlpackrkt_call* call,
                                               const double* x, int64_t rows,
                                               int64_t cols, double low,
                                               double high, double* data_min,
                                               double* data_max, double* scale,
                                               double* min);
MLPACKRKT_API int mlpackrkt_max_abs_scaler_fit(mlpackrkt_call* call,
                                               const double* x, int64_t rows,
                                               int64_t cols, double* scale);

// x * factor + term and (x - term) / divisor, with an element of `factor`,
// `divisor` and `term` per column. Each may be null, and its step is left out.
MLPACKRKT_API int mlpackrkt_multiply_add(mlpackrkt_call* call, const double* x,
                                         int64_t rows, int64_t cols,
                                         const double* factor,
                                         const double* term, double* out);
MLPACKRKT_API int mlpackrkt_subtract_divide(mlpackrkt_call* call,
                                            const double* x, int64_t rows,
                                            int64_t cols, const double* term,
                                            const double* divisor, double* out);

// With k = min(rows, cols), `components` is k x cols and `explained_variance`
// has k elements. `mean` has an element per column.
MLPACKRKT_API int mlpackrkt_pca_fit(mlpackrkt_call* call, const double* x,
                                    int64_t rows, int64_t cols,
                                    double* components,
                                    double* explained_variance, double* mean);

// (x - mean) * components^T, which is rows x n_components, and for such an `x`,
// x * components + mean. `components` is n_components x cols, and `mean` may be
// null.
MLPACKRKT_API int mlpackrkt_project(mlpackrkt_call* call, const double* x,
                                    int64_t rows, int64_t cols,
                                    const double* components,
                                    int64_t n_components, const double* mean,
                                    double* out);
MLPACKRKT_API int mlpackrkt_reconstruct(mlpackrkt_call* call, const double* x,
                                        int64_t rows, int64_t n_components,
                                        const double* components, int64_t cols,
                                        const double* mean, double* out);

typedef struct mlpackrkt_tsvd_options {
  int64_t rows;
  int64_t cols;
  int64_t n_components;  // at most min(rows, cols)
  int64_t n_oversamples;
  int64_t n_iter;
  int64_t random_state;
} mlpackrkt_tsvd_options;

// `components` is n_components x cols, and the rest have n_components elements.
MLPACKRKT_API int mlpackrkt_tsvd_fit(mlpackrkt_call* call,
                                     const mlpackrkt_tsvd_options* options,
                                     const double* x, double* components,
                                     double* singular_values,
                                     double* explained_variance,
                                     double* explained_variance_ratio);

enum { MLPACKRKT_NMF_INIT_RANDOM = 0, MLPACKRKT_NMF_INIT_GIVEN = 1 };
enum {
  MLPACKRKT_NMF_MU_FROBENIUS = 0,
  MLPACKRKT_NMF_MU_DIVERGENCE = 1,
  MLPACKRKT_NMF_ALS = 2
};

typedef struct mlpackrkt_nmf_options {
  int64_t rows;
  int64_t cols;
  int64_t n_components;
  int64_t init;
  int64_t update;
  int64_t max_iter;
  int64_t random_state;
  double tol;
} mlpackrkt_nmf_options;

// `components` is n_components x cols and `scores` is rows x n_components. Both
// are also read when `init` is GIVEN.
MLPACKRKT_API int mlpackrkt_nmf_fit(mlpackrkt_call* call,
                                    const mlpackrkt_nmf_options* options,
                                    const double* x, double* components,
                                    double* scores, int64_t* n_iter,
                                    double* reconstruction_err);

enum {
  MLPACKRKT_KERNEL_LINEAR = 0,
  MLPACKRKT_KERNEL_POLY = 1,
  MLPACKRKT_KERNEL_RBF = 2,
  MLPACKRKT_KERNEL_SIGMOID = 3,
  MLPACKRKT_KERNEL_COSINE = 4
};

// A kernel reads only the parameters that scikit-learn's kernel of that name
// has.
typedef struct mlpackrkt_kernel {
  int64_t kind;
  double gamma;
  double degree;  // a whole number
  double coef0;
} mlpackrkt_kernel;

typedef struct mlpackrkt_kernel_pca_options {
  int64_t rows;
  int64_t cols;
  int64_t n_components;  // at most rows
  mlpackrkt_kernel kernel;
} mlpackrkt_kernel_pca_options;

// `eigenvalues` has n_components elements, and the rest are rows x
// n_components. Where an eigenvalue is 0, so are the scores.
MLPACKRKT_API int mlpackrkt_kernel_pca_fit(
    mlpackrkt_call* call, const mlpackrkt_kernel_pca_options* options,
    const double* x, double* eigenvalues, double* eigenvectors, double* scores);

enum { MLPACKRKT_NYSTROEM_RANDOM = 0, MLPACKRKT_NYSTROEM_KMEANS = 1 };

// `components` is n_components x cols and `out` is rows x n_components.
MLPACKRKT_API int mlpackrkt_nystroem_fit(mlpackrkt_call* call, const double* x,
                                         int64_t rows, int64_t cols,
                                         int64_t n_components,
                                         int64_t selection,
                                         int64_t random_state,
                                         double* components);
MLPACKRKT_API int mlpackrkt_nystroem_transform(
    mlpackrkt_call* call, const mlpackrkt_kernel* kernel, const double* x,
    int64_t rows, int64_t cols, const double* components, int64_t n_components,
    double* out);

typedef struct mlpackrkt_radical_options {
  int64_t rows;
  int64_t cols;
  int64_t replicates;
  int64_t angles;
  int64_t sweeps;
  int64_t random_state;
  double noise_std_dev;
} mlpackrkt_radical_options;

// (x - mean) * components^T are the sources. `mixing` is the inverse of
// `components`, and both are cols x cols.
MLPACKRKT_API int mlpackrkt_radical_fit(
    mlpackrkt_call* call, const mlpackrkt_radical_options* options,
    const double* x, double* components, double* mixing, double* mean);

enum {
  MLPACKRKT_EUCLIDEAN = 0,
  MLPACKRKT_MANHATTAN = 1,
  MLPACKRKT_CHEBYSHEV = 2,
  MLPACKRKT_COSINE = 3
};

typedef struct mlpackrkt_neighbors mlpackrkt_neighbors;

// Keeps a copy of the rows. Any number of threads can search one `*fitted`, and
// the caller frees it. Freeing a null one does nothing.
MLPACKRKT_API int mlpackrkt_neighbors_fit(mlpackrkt_call* call, const double* x,
                                          int64_t rows, int64_t cols,
                                          int64_t metric,
                                          mlpackrkt_neighbors** fitted);
MLPACKRKT_API void mlpackrkt_neighbors_free(mlpackrkt_neighbors* fitted);

// The `n_neighbors` fitted rows nearest each row of `x`, or furthest from it,
// in that order. Where `x` is null, those of each fitted row, which leave out
// itself, and `rows` is their number. Both results are rows x n_neighbors.
MLPACKRKT_API int mlpackrkt_neighbors_ranked(
    mlpackrkt_call* call, const mlpackrkt_neighbors* fitted, const double* x,
    int64_t rows, int64_t n_neighbors, int64_t furthest, double* distances,
    int64_t* indices);

// The fitted rows at most `radius` from each row of `x`, nearest first. Those
// of row i fill the elements from starts[i] up to starts[i + 1]. The first
// entry finds the rows + 1 elements of `starts`, whose last is the length of
// the second's results.
MLPACKRKT_API int mlpackrkt_neighbors_count_within(
    mlpackrkt_call* call, const mlpackrkt_neighbors* fitted, const double* x,
    int64_t rows, double radius, int64_t* starts);
MLPACKRKT_API int mlpackrkt_neighbors_within(
    mlpackrkt_call* call, const mlpackrkt_neighbors* fitted, const double* x,
    int64_t rows, double radius, const int64_t* starts, double* distances,
    int64_t* indices);

// The fitted rows, in the order they were given, rows x cols: for a cosine
// tree, each divided by its length, as the tree holds them.
MLPACKRKT_API int mlpackrkt_neighbors_rows(mlpackrkt_call* call,
                                           const mlpackrkt_neighbors* fitted,
                                           int64_t rows, int64_t cols,
                                           double* x);
// The tree mlpackrkt_neighbors_fit builds from rows it wrote, as they are:
// cosine rows are not divided again.
MLPACKRKT_API int mlpackrkt_neighbors_rebuild(mlpackrkt_call* call,
                                              const double* x, int64_t rows,
                                              int64_t cols, int64_t metric,
                                              mlpackrkt_neighbors** fitted);

enum {
  MLPACKRKT_GAUSSIAN = 0,
  MLPACKRKT_TOPHAT = 1,
  MLPACKRKT_EPANECHNIKOV = 2,
  MLPACKRKT_EXPONENTIAL = 3,
  MLPACKRKT_LINEAR = 4
};

typedef struct mlpackrkt_density mlpackrkt_density;

// Keeps a copy of the rows, as mlpackrkt_neighbors_fit does.
MLPACKRKT_API int mlpackrkt_density_fit(mlpackrkt_call* call, const double* x,
                                        int64_t rows, int64_t cols,
                                        mlpackrkt_density** fitted);
MLPACKRKT_API void mlpackrkt_density_free(mlpackrkt_density* fitted);

// For each row of `x`, the logarithm of a sum over the fitted rows, of a weight
// times the kernel of the row's distance in bandwidths. The kernel is 1 at a
// distance of 0. The sum is off by at most `rtol` of itself.
MLPACKRKT_API int mlpackrkt_density_log(mlpackrkt_call* call,
                                        const mlpackrkt_density* fitted,
                                        const double* x, int64_t rows,
                                        int64_t kernel, double bandwidth,
                                        double rtol, double log_weight,
                                        double* densities);
// The fitted rows, in the order they were given, rows x cols.
MLPACKRKT_API int mlpackrkt_density_rows(mlpackrkt_call* call,
                                         const mlpackrkt_density* fitted,
                                         int64_t rows, int64_t cols, double* x);
// mlpackrkt_density_fit, naming the rows "rows".
MLPACKRKT_API int mlpackrkt_density_rebuild(mlpackrkt_call* call,
                                            const double* x, int64_t rows,
                                            int64_t cols,
                                            mlpackrkt_density** fitted);

enum { MLPACKRKT_GINI = 0, MLPACKRKT_ENTROPY = 1 };
enum { MLPACKRKT_BEST = 0, MLPACKRKT_RANDOM = 1 };

// max_depth 0 is no limit; the root is at depth 0. criterion and n_classes are
// the classifier's. Tree t of n_estimators is seeded by (random_state, t). With
// bootstrap, it fits max_samples rows drawn with replacement from all rows, as
// whole-number weights times sample_weight; otherwise every row once.
typedef struct mlpackrkt_tree_options {
  int64_t rows;
  int64_t cols;
  int64_t criterion;
  int64_t n_classes;
  int64_t max_depth;
  int64_t min_samples_leaf;
  int64_t max_features;
  int64_t random_state;
  int64_t n_estimators;  // at least 1; a decision tree is 1
  int64_t bootstrap;     // 0 or 1
  int64_t max_samples;   // 1 to rows with bootstrap, and otherwise ignored
  int64_t splitter;      // MLPACKRKT_BEST or MLPACKRKT_RANDOM
} mlpackrkt_tree_options;

// Trees in one set of arrays: tree t is nodes starts[t] to starts[t + 1] - 1,
// its root first and in pre-order, so a left child is its parent's index + 1.
// left and right are indices within the tree, and -1 at a leaf, where feature
// is -2 and threshold -2.0. A row goes left when x[feature] <= threshold.
// value is n_nodes x width: the shares of each class in the weight, or the
// weighted mean. n_node_samples counts the rows of weight above 0, and impurity
// is the Gini impurity, the entropy in bits or the weighted variance.
typedef struct mlpackrkt_tree_arrays {
  int64_t* starts;
  int64_t* feature;
  int64_t* left;
  int64_t* right;
  int64_t* n_node_samples;
  double* threshold;
  double* weighted_n_node_samples;
  double* impurity;
  double* value;
} mlpackrkt_tree_arrays;

typedef struct mlpackrkt_trees mlpackrkt_trees;

// y holds the codes 0 to n_classes - 1, or the targets. sample_weight may be
// null. Writes a set of n_estimators trees, in their order, that the caller
// frees, and its number of nodes, which sizes the arrays to copy it to.
MLPACKRKT_API int mlpackrkt_tree_classifier_fit(
    mlpackrkt_call* call, const mlpackrkt_tree_options* options,
    const double* x, const int64_t* y, const double* sample_weight,
    mlpackrkt_trees** grown, int64_t* n_nodes);
MLPACKRKT_API int mlpackrkt_tree_regressor_fit(
    mlpackrkt_call* call, const mlpackrkt_tree_options* options,
    const double* x, const double* y, const double* sample_weight,
    mlpackrkt_trees** grown, int64_t* n_nodes);
MLPACKRKT_API int mlpackrkt_trees_copy(mlpackrkt_call* call,
                                       const mlpackrkt_trees* grown,
                                       const mlpackrkt_tree_arrays* out);
MLPACKRKT_API void mlpackrkt_trees_free(mlpackrkt_trees* grown);

// out is rows x width: the mean over the trees, added in their order, of the
// value of the leaf that each row reaches. Any number of threads can read the
// arrays at once.
MLPACKRKT_API int mlpackrkt_trees_predict(mlpackrkt_call* call,
                                          const mlpackrkt_tree_arrays* trees,
                                          int64_t n_trees, int64_t width,
                                          const double* x, int64_t rows,
                                          int64_t cols, double* out);

// criterion and max_depth as in mlpackrkt_tree_options. Every tree tries every
// column, in an order drawn from random_state.
typedef struct mlpackrkt_adaboost_options {
  int64_t rows;
  int64_t cols;
  int64_t n_classes;     // at least 1
  int64_t n_estimators;  // at least 1
  int64_t criterion;
  int64_t max_depth;         // 0 is no limit
  int64_t min_samples_leaf;  // at least 1
  int64_t random_state;
} mlpackrkt_adaboost_options;

// mlpack's AdaBoost of decision trees, with its tolerance 0, on the codes y, 0
// to n_classes - 1, flattened into a set of trees the caller frees with
// mlpackrkt_trees_free and copies with mlpackrkt_trees_copy. Writes the number
// of trees and of nodes. A leaf's value row is mlpack's class probabilities
// at it; an inner node's value row, and every node's n_node_samples,
// weighted_n_node_samples and impurity, are 0. Refuses a fit whose trees'
// weights are not finite or add up to no more than 0.
MLPACKRKT_API int mlpackrkt_adaboost_fit(
    mlpackrkt_call* call, const mlpackrkt_adaboost_options* options,
    const double* x, const int64_t* y, mlpackrkt_trees** grown,
    int64_t* n_trees, int64_t* n_nodes);
// The weight of each tree in the vote, twice mlpack's alpha: n_trees elements.
MLPACKRKT_API int mlpackrkt_adaboost_weights(mlpackrkt_call* call,
                                             const mlpackrkt_trees* grown,
                                             double* weights);

typedef struct mlpackrkt_boosted {
  const mlpackrkt_tree_arrays* trees;  // width n_classes
  const double* weights;               // n_trees, twice each alpha
  int64_t n_trees;
  int64_t n_classes;
  int64_t n_features;
} mlpackrkt_boosted;

// For each row of x, mlpack's AdaBoost::Classify over the trees in labels,
// and in probabilities, rows x n_classes, the softmax over the classes of
// n_classes * s / (n_classes - 1)^2, where s is the class's share of the vote;
// 1 with one class. Either output may be null. Any number of threads can read
// the arrays at once.
MLPACKRKT_API int mlpackrkt_adaboost_predict(mlpackrkt_call* call,
                                             const mlpackrkt_boosted* model,
                                             const double* x, int64_t rows,
                                             int64_t cols, int64_t* labels,
                                             double* probabilities);

#ifdef __cplusplus
}
#endif

#include "mlpackrkt_hmm.h"
#include "mlpackrkt_mixture.h"
#include "mlpackrkt_naive_bayes.h"

#endif
