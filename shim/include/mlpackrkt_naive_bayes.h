#ifndef MLPACKRKT_NAIVE_BAYES_H
#define MLPACKRKT_NAIVE_BAYES_H

#include "mlpackrkt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlpackrkt_gaussian_nb_options {
  int64_t rows;  // at least 1
  int64_t cols;
  int64_t n_classes;  // at least 1
  double var_smoothing;
} mlpackrkt_gaussian_nb_options;

// mlpack's naive Bayes classifier on the codes y, 0 to n_classes - 1. Writes
// each class's count of rows, and its means and variances, n_classes x cols.
// The variances divide by the count, not by one less, and nothing is added to
// them. A class without rows gets zeros. epsilon is var_smoothing times the
// largest variance of a column of x.
MLPACKRKT_API int mlpackrkt_gaussian_nb_fit(
    mlpackrkt_call* call, const mlpackrkt_gaussian_nb_options* options,
    const double* x, const int64_t* y, double* class_count, double* theta,
    double* var, double* epsilon);

typedef struct mlpackrkt_gaussian_nb {
  const double* theta;  // n_classes x n_features
  const double* var;    // n_classes x n_features, epsilon added
  const double* prior;  // n_classes
  int64_t n_classes;
  int64_t n_features;
} mlpackrkt_gaussian_nb;

// For each row of x, mlpack's NaiveBayesClassifier::Classify: the code of the
// likeliest class, the first of equal ones, in labels, and in probabilities,
// rows x n_classes, each class's probability. Either output may be null.
// Refuses a row that every class gives a likelihood of 0 in logarithms too.
// Any number of threads can read the arrays at once.
MLPACKRKT_API int mlpackrkt_gaussian_nb_predict(
    mlpackrkt_call* call, const mlpackrkt_gaussian_nb* model, const double* x,
    int64_t rows, int64_t cols, int64_t* labels, double* probabilities);

#ifdef __cplusplus
}
#endif

#endif
