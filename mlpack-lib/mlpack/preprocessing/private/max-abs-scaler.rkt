#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-matrix check-result)
         (only-in "columnwise.rkt" multiply-add subtract-divide))

(provide max-abs-scaler-fit
         max-abs-scaler-fit-transform
         max-abs-scaler-inverse-transform
         (struct-out max-abs-scaler-result)
         max-abs-scaler-transform)

(struct max-abs-scaler-result (scale))

(define-native mlpackrkt-max-abs-scaler-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define (fit who X)
  (check-matrix who 'X X)
  (define cols (host-matrix-cols X))
  (define scale (blank-vector cols 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-max-abs-scaler-fit call
                                               (host-matrix-memory X)
                                               (host-matrix-rows X)
                                               cols
                                               (host-vector-memory scale))))
  (max-abs-scaler-result scale))

(define (transform who result X)
  (check-result who 'max-abs-scaler-result max-abs-scaler-result? result)
  (subtract-divide who X #f (max-abs-scaler-result-scale result)))

(define/who (max-abs-scaler-fit who X) (fit who X))

(define/who (max-abs-scaler-transform who result X) (transform who result X))

(define/who (max-abs-scaler-inverse-transform who result X)
  (check-result who 'max-abs-scaler-result max-abs-scaler-result? result)
  (multiply-add who X (max-abs-scaler-result-scale result) #f))

(define/who (max-abs-scaler-fit-transform who X)
  (define result (fit who X))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide max-abs-scaler-kind) ;; noqa
  (define-model-kind max-abs-scaler-kind max-abs-scaler-result [scale float64-vector]))
