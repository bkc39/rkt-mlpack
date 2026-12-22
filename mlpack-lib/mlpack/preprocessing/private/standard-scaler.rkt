#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-matrix check-result)
         (only-in "columnwise.rkt" check-fitted multiply-add subtract-divide))

(provide standard-scaler-fit
         standard-scaler-fit-transform
         standard-scaler-inverse-transform
         standard-scaler-params
         (struct-out standard-scaler-result)
         standard-scaler-transform)

(struct standard-scaler-result (mean scale with-mean))

(define-hyperparameters standard-scaler-params
  [with-mean #t]
  [with-std #t])

(define-native mlpackrkt-standard-scaler-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _pointer -> _int))

(define (fit who X with-mean with-std)
  (check-matrix who 'X X)
  (define cols (host-matrix-cols X))
  (define mean (blank-vector cols 'float64))
  (define scale (and with-std (blank-vector cols 'float64)))
  (call-native who
               (lambda (call)
                 (mlpackrkt-standard-scaler-fit call
                                                (host-matrix-memory X)
                                                (host-matrix-rows X)
                                                cols
                                                (host-vector-memory mean)
                                                (and scale (host-vector-memory scale)))))
  (standard-scaler-result mean scale (and with-mean #t)))

(define (checked-shift who result X)
  (check-result who 'standard-scaler-result standard-scaler-result? result)
  (check-matrix who 'X X)
  (define mean (standard-scaler-result-mean result))
  (check-fitted who mean X)
  (and (standard-scaler-result-with-mean result) mean))

(define (transform who result X)
  (define shift (checked-shift who result X))
  (subtract-divide who X shift (standard-scaler-result-scale result)))

(define/who (standard-scaler-fit who X #:hyperparameters standard-scaler-params)
  (fit who X with-mean with-std))

(define/who (standard-scaler-transform who result X) (transform who result X))

(define/who (standard-scaler-inverse-transform who result X)
  (define shift (checked-shift who result X))
  (multiply-add who X (standard-scaler-result-scale result) shift))

(define/who (standard-scaler-fit-transform who X #:hyperparameters standard-scaler-params)
  (define result (fit who X with-mean with-std))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide standard-scaler-kind) ;; noqa
  (define-model-kind standard-scaler-kind
                     standard-scaler-result
                     [mean float64-vector]
                     [scale (or-false float64-vector)]
                     [with-mean boolean]))
