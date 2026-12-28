#ifndef MLPACKRKT_HMM_H
#define MLPACKRKT_HMM_H

#include "mlpackrkt.h"

#ifdef __cplusplus
extern "C" {
#endif

// Sequences one after the other. rows or symbols is null.
typedef struct mlpackrkt_sequences {
  const double* rows;      // n_rows x n_features, row-major
  const int64_t* symbols;  // n_rows, from 0 to n_features - 1
  const int64_t* lengths;  // n_sequences, each at least 1, with a sum of n_rows
  int64_t n_rows;
  int64_t n_features;  // columns, or how many symbols there are
  int64_t n_sequences;
} mlpackrkt_sequences;

#define MLPACKRKT_HMM_FULL 0
#define MLPACKRKT_HMM_DIAGONAL 1
#define MLPACKRKT_HMM_CATEGORICAL 2

// A hidden Markov model. The arrays are row-major. Only a fit writes to them.
typedef struct mlpackrkt_hmm {
  double* startprob;     // n_components
  double* transmat;      // n_components x n_components, from the row's state
  double* weights;       // n_components x n_mix, or null if n_mix is 1
  double* means;         // n_components x n_mix x n_features
  double* covariances;   // the same x n_features if full
  double* emissionprob;  // n_components x n_features, if categorical
  int64_t emission;      // which of the three
  int64_t n_components;
  int64_t n_mix;  // 1 for single Gaussians, which are all there are so far
  int64_t n_features;
} mlpackrkt_hmm;

typedef struct mlpackrkt_hmm_options {
  int64_t n_iter;  // at least 0
  int64_t random_state;
  int64_t given;  // whether the model holds the start
  double tol;
  double reg_covar;
} mlpackrkt_hmm_options;

// mlpack's Baum-Welch, from the model given or from a start of our own; or,
// with states, which holds each row's, its count of them. The model holds the
// fitted one afterwards. log_likelihood is that of all sequences under it.
// converged is whether tol stopped the fit.
MLPACKRKT_API int mlpackrkt_hmm_fit(mlpackrkt_call* call,
                                    const mlpackrkt_hmm_options* options,
                                    const mlpackrkt_sequences* x,
                                    const int64_t* states,
                                    const mlpackrkt_hmm* model,
                                    double* log_likelihood, int64_t* n_iter,
                                    int64_t* converged);

// The likeliest path through each sequence, in states, and the logarithm of the
// product of their probabilities; each state's probability at each row, n_rows
// x n_components; and the total log-likelihood. Any may be null. Refuses a
// sequence of probability 0, unless only log_likelihood is asked for.
MLPACKRKT_API int mlpackrkt_hmm_predict(
    mlpackrkt_call* call, const mlpackrkt_hmm* model,
    const mlpackrkt_sequences* x, int64_t* states, double* path_log_probability,
    double* probabilities, double* log_likelihood);

// One sequence of n rows drawn from the model, in rows or in symbols, and the
// state of each.
MLPACKRKT_API int mlpackrkt_hmm_sample(mlpackrkt_call* call,
                                       const mlpackrkt_hmm* model,
                                       int64_t random_state, int64_t n,
                                       double* rows, int64_t* symbols,
                                       int64_t* states);

#ifdef __cplusplus
}
#endif

#endif
