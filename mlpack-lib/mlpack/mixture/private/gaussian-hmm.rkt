#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters))

(provide gaussian-hmm-fit
         gaussian-hmm-params)

(define-result gaussian-hmm-result
               (startprob transmat means covariances converged n-iter log-likelihood)
               #:problem gaussian-hmm-problem)

(define (gaussian-hmm-problem . _)
  #f)

(define-hyperparameters gaussian-hmm-params
  [warm-start #f]
  [n-components 1]
  [covariance-type 'diag]
  [tol 1e-2]
  [reg-covar 1e-6]
  [n-iter 10]
  [random-state 0])

(define/who (gaussian-hmm-fit who
                              X
                              #:states [states #f]
                              #:lengths [lengths #f]
                              #:hyperparameters gaussian-hmm-params)
  (raise-mlpack who "not written yet"))
