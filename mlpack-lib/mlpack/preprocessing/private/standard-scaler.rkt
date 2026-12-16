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
         (only-in racket/match match-define)
         (only-in "columnwise.rkt" multiply-add subtract-divide))

(provide standard-scaler-fit
         standard-scaler-fit-transform
         standard-scaler-inverse-transform
         standard-scaler-params
         (struct-out standard-scaler-result)
         standard-scaler-transform)

(struct standard-scaler-result (mean scale))

(define-hyperparameters standard-scaler-params
  [with-mean #t]
  [with-std #t])

(define-native mlpackrkt-standard-scaler-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _pointer -> _int))

(define (fit who X with-mean with-std)
  (check-matrix who 'X X)
  (define cols (host-matrix-cols X))
  (define mean (blank-vector cols 'float64))
  (define scale (blank-vector cols 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-standard-scaler-fit call
                                                (host-matrix-memory X)
                                                (host-matrix-rows X)
                                                cols
                                                (host-vector-memory mean)
                                                (host-vector-memory scale))))
  (standard-scaler-result (and with-mean mean) (and with-std scale)))

(define (transform who result X)
  (check-result who 'standard-scaler-result standard-scaler-result? result)
  (match-define (standard-scaler-result mean scale) result)
  (subtract-divide who X mean scale))

(define/who (standard-scaler-fit who X #:hyperparameters standard-scaler-params)
  (fit who X with-mean with-std))

(define/who (standard-scaler-transform who result X) (transform who result X))

(define/who (standard-scaler-inverse-transform who result X)
  (check-result who 'standard-scaler-result standard-scaler-result? result)
  (match-define (standard-scaler-result mean scale) result)
  (multiply-add who X scale mean))

(define/who (standard-scaler-fit-transform who X #:hyperparameters standard-scaler-params)
  (define result (fit who X with-mean with-std))
  (values result (transform who result X)))
