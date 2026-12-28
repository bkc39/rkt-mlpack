#lang racket/base

(require (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in "categorical-hmm.rkt" categorical-hmm-result?)
         (only-in "gaussian-hmm.rkt" gaussian-hmm-result?))

(provide hmm-decode
         hmm-predict
         hmm-predict-proba
         hmm-result?
         hmm-sample
         hmm-score)

(define (hmm-result? v)
  (or (gaussian-hmm-result? v) (categorical-hmm-result? v)))

(define/who (hmm-predict who result X #:lengths [lengths #f]) (raise-mlpack who "not written yet"))

(define/who (hmm-predict-proba who result X #:lengths [lengths #f])
  (raise-mlpack who "not written yet"))

(define/who (hmm-decode who result X #:lengths [lengths #f]) (raise-mlpack who "not written yet"))

(define/who (hmm-score who result X #:lengths [lengths #f]) (raise-mlpack who "not written yet"))

(define/who (hmm-sample who result [n-samples 1] #:random-state [random-state 0])
  (raise-mlpack who "not written yet"))
