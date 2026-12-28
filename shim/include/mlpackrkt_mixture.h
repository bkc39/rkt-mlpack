#ifndef MLPACKRKT_MIXTURE_H
#define MLPACKRKT_MIXTURE_H

#include "mlpackrkt.h"

#ifdef __cplusplus
extern "C" {
#endif

// A mixture of Gaussians. The arrays are row-major.
typedef struct mlpackrkt_gaussians {
  const double* weights;      // n_components, at least 0, with a sum of 1
  const double* means;        // n_components x n_features
  const double* covariances;  // n_components x n_features x n_features, each
                              // symmetric, or n_components x n_features
  int64_t n_components;
  int64_t n_features;
  int64_t diagonal;  // whether covariances holds variances alone
} mlpackrkt_gaussians;

typedef struct mlpackrkt_gaussian_mixture_options {
  int64_t rows;  // at least 2
  int64_t cols;
  int64_t n_components;  // 1 to rows
  int64_t diagonal;
  int64_t max_iter;  // at least 0
  int64_t random_state;
  int64_t given;  // whether weights, means and covariances hold the start
  double tol;
  double reg_covar;
} mlpackrkt_gaussian_mixture_options;

// mlpack's EM for a mixture, from the clusters of a k-means or from the model
// given in weights, means and covariances, which hold the fitted one
// afterwards, laid out as in mlpackrkt_gaussians. Stops after max_iter steps,
// or at the step after one that changed the mean log density of the rows by at
// most tol. lower_bound is that mean under the fitted model. n_iter takes two
// numbers: the steps, and whether tol stopped them.
MLPACKRKT_API int mlpackrkt_gaussian_mixture_fit(
    mlpackrkt_call* call, const mlpackrkt_gaussian_mixture_options* options,
    const double* x, double* weights, double* means, double* covariances,
    double* lower_bound, int64_t* n_iter);

// For each row of x: the most probable component, the first of equal ones, in
// labels; each component's probability, rows x n_components, in probabilities;
// the logarithm of the mixture's density in log_densities. Any may be null.
// Refuses a row whose density is 0 even in logarithms, unless only
// log_densities is asked for. Any number of threads can read the model at once.
MLPACKRKT_API int mlpackrkt_gaussian_mixture_predict(
    mlpackrkt_call* call, const mlpackrkt_gaussians* model, const double* x,
    int64_t rows, int64_t cols, int64_t* labels, double* probabilities,
    double* log_densities);

// n rows drawn from the mixture, in x, and the component of each.
MLPACKRKT_API int mlpackrkt_gaussian_mixture_sample(
    mlpackrkt_call* call, const mlpackrkt_gaussians* model,
    int64_t random_state, int64_t n, double* x, int64_t* components);

// The first component whose covariance cannot be used, or -1, and why. Does not
// read the weights, which may be null.
#define MLPACKRKT_GAUSSIAN_NOT_SYMMETRIC 1
#define MLPACKRKT_GAUSSIAN_NOT_DEFINITE 2
MLPACKRKT_API int mlpackrkt_gaussians_check(mlpackrkt_call* call,
                                            const mlpackrkt_gaussians* model,
                                            int64_t* component, int64_t* why);

#ifdef __cplusplus
}
#endif

#endif
