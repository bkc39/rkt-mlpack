#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters))

(provide gaussian-mixture-fit
         gaussian-mixture-params
         gaussian-mixture-predict
         gaussian-mixture-predict-proba
         gaussian-mixture-sample
         gaussian-mixture-score-samples)

(define-result gaussian-mixture-result
               (weights means covariances converged n-iter lower-bound)
               #:problem (lambda _ #f))

(define-hyperparameters gaussian-mixture-params
  [warm-start #f]
  [n-components 1]
  [covariance-type 'full]
  [tol 1e-3]
  [reg-covar 1e-6]
  [max-iter 100]
  [random-state 0])

(define (unwritten who)
  (raise-mlpack who "not written"))

(define/who (gaussian-mixture-fit who X #:hyperparameters gaussian-mixture-params) (unwritten who))
(define/who (gaussian-mixture-predict who result X) (unwritten who))
(define/who (gaussian-mixture-predict-proba who result X) (unwritten who))
(define/who (gaussian-mixture-score-samples who result X) (unwritten who))
(define/who (gaussian-mixture-sample who result [n-samples 1] #:random-state [random-state 0])
  (unwritten who))
