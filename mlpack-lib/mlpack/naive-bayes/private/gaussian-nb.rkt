#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters))

(provide gaussian-nb-fit
         gaussian-nb-params
         gaussian-nb-predict
         gaussian-nb-predict-proba
         gaussian-nb-result-priors
         gaussian-nb-result-raw-var
         gaussian-nb-result-var-smoothing)

(define-result gaussian-nb-result
               (labels class-count theta raw-var epsilon var-smoothing priors)
               #:public (classes class-count class-prior theta var epsilon n-features-in))

(define-hyperparameters gaussian-nb-params
  [priors #f]
  [var-smoothing 1e-9])

(define (unwritten who . _)
  (raise-mlpack who "not written yet"))

(define/who (gaussian-nb-fit who X y #:hyperparameters gaussian-nb-params)
  (unwritten who X y priors var-smoothing))

(define/who (gaussian-nb-predict who result X) (unwritten who result X))

(define/who (gaussian-nb-predict-proba who result X) (unwritten who result X))

(define/who (gaussian-nb-result-classes who result) (unwritten who result))

(define/who (gaussian-nb-result-class-prior who result) (unwritten who result))

(define/who (gaussian-nb-result-var who result) (unwritten who result))

(define/who (gaussian-nb-result-n-features-in who result) (unwritten who result))

(module+ model
  (provide gaussian-nb-result))
