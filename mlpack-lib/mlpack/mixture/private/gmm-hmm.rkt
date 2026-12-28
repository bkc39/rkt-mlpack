#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters))

(provide gmm-hmm-fit
         gmm-hmm-params)

(define-result gmm-hmm-result
               (startprob transmat weights means covariances converged n-iter log-likelihood)
               #:problem gmm-hmm-problem)

(define (gmm-hmm-problem . _)
  "not written")

(define-hyperparameters gmm-hmm-params
  [warm-start #f]
  [n-components 1]
  [n-mix 1]
  [covariance-type 'diag]
  [tol 1e-2]
  [reg-covar 1e-6]
  [n-iter 10]
  [random-state 0])

(define/who (gmm-hmm-fit who
                         _X
                         #:states [_states #f]
                         #:lengths [_lengths #f]
                         #:hyperparameters gmm-hmm-params)
  (raise-mlpack who "not written"))
