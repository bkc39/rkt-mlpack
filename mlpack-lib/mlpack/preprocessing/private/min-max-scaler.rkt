#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-matrix check-result)
         (only-in racket/match match match-define)
         (only-in "columnwise.rkt" multiply-add subtract-divide))

(provide min-max-scaler-fit
         min-max-scaler-fit-transform
         min-max-scaler-inverse-transform
         min-max-scaler-params
         (struct-out min-max-scaler-result)
         min-max-scaler-transform)

(struct min-max-scaler-result (data-min data-max scale min))

(define-hyperparameters min-max-scaler-params
  [feature-range '(0 1)])

(define-native mlpackrkt-min-max-scaler-fit
               (_fun #:blocking?
                     #t
                     _pointer
                     _pointer
                     _int64
                     _int64
                     _double
                     _double
                     _pointer
                     _pointer
                     _pointer
                     _pointer
                     -> _int))

(define (range-ends who feature-range)
  (match feature-range
    [(list (? real? (app real->double-flonum low)) (? real? (app real->double-flonum high)))
     #:when (< 0.0 (- high low) +inf.0)
     (values low high)]
    [_
     (raise-mlpack who
                   "feature-range: expected a list of two finite reals, the lower first, got ~e"
                   feature-range)]))

(define (fit who X feature-range)
  (check-matrix who 'X X)
  (define-values (low high) (range-ends who feature-range))
  (define cols (host-matrix-cols X))
  (define data-min (blank-vector cols 'float64))
  (define data-max (blank-vector cols 'float64))
  (define scale (blank-vector cols 'float64))
  (define min (blank-vector cols 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-min-max-scaler-fit call
                                               (host-matrix-memory X)
                                               (host-matrix-rows X)
                                               cols
                                               low
                                               high
                                               (host-vector-memory data-min)
                                               (host-vector-memory data-max)
                                               (host-vector-memory scale)
                                               (host-vector-memory min))))
  (min-max-scaler-result data-min data-max scale min))

(define (transform who result X)
  (check-result who 'min-max-scaler-result min-max-scaler-result? result)
  (match-define (min-max-scaler-result _ _ scale min) result)
  (multiply-add who X scale min))

(define/who (min-max-scaler-fit who X #:hyperparameters min-max-scaler-params)
  (fit who X feature-range))

(define/who (min-max-scaler-transform who result X) (transform who result X))

(define/who (min-max-scaler-inverse-transform who result X)
  (check-result who 'min-max-scaler-result min-max-scaler-result? result)
  (match-define (min-max-scaler-result _ _ scale min) result)
  (subtract-divide who X min scale))

(define/who (min-max-scaler-fit-transform who X #:hyperparameters min-max-scaler-params)
  (define result (fit who X feature-range))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide min-max-scaler-kind) ;; noqa
  (define-model-kind min-max-scaler-kind
                     min-max-scaler-result
                     [data-min float64-vector]
                     [data-max float64-vector]
                     [scale float64-vector]
                     [min float64-vector]))
