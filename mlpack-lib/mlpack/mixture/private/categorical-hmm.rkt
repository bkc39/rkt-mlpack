#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters))

(provide categorical-hmm-fit
         categorical-hmm-params)

(define-result categorical-hmm-result
               (startprob transmat emissionprob converged n-iter log-likelihood)
               #:problem categorical-hmm-problem)

(define (categorical-hmm-problem . _)
  #f)

(define-hyperparameters categorical-hmm-params
  [warm-start #f]
  [n-components 1]
  [n-features #f]
  [tol 1e-2]
  [n-iter 10]
  [random-state 0])

(define/who (categorical-hmm-fit who
                                 X
                                 #:states [states #f]
                                 #:lengths [lengths #f]
                                 #:hyperparameters categorical-hmm-params)
  (raise-mlpack who "not written yet"))
