#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory
                  matrix-transpose)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-matrix check-nonnegative check-result)
         (only-in "projection.rkt" project reconstruct))

(provide radical-fit
         radical-fit-transform
         radical-inverse-transform
         radical-params
         radical-transform)

(define-result radical-result (components mixing mean))

(define-hyperparameters radical-params
  [noise-std-dev 0.175]
  [replicates 30]
  [angles 150]
  [sweeps #f]
  [random-state 0])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [replicates _int64]
   [angles _int64]
   [sweeps _int64]
   [random-state _int64]
   [noise-std-dev _double])
  #:malloc-mode 'atomic-interior)

(define-native mlpackrkt-radical-fit
               (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer
                     -> _int))

(define (fit who X noise-std-dev replicates angles sweeps random-state)
  (check-matrix who 'X X)
  (check-nonnegative who 'noise-std-dev noise-std-dev)
  (check-count who 'replicates replicates)
  (check-count who 'angles angles)
  (when sweeps
    (check-count who 'sweeps sweeps))
  (check-count who 'random-state random-state #:least 0)
  (define cols (host-matrix-cols X))
  (define options
    (make-options (host-matrix-rows X)
                  cols
                  replicates
                  angles
                  (or sweeps (max 1 (sub1 cols)))
                  random-state
                  (real->double-flonum noise-std-dev)))
  (define components (blank-matrix cols cols))
  (define mixing (blank-matrix cols cols))
  (define mean (blank-vector cols 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-radical-fit call
                                        options
                                        (host-matrix-memory X)
                                        (host-matrix-memory components)
                                        (host-matrix-memory mixing)
                                        (host-vector-memory mean))))
  (radical-result components mixing mean))

(define (transform who result X)
  (check-result who 'radical-result radical-result? result)
  (project who X (radical-result-components result) (radical-result-mean result)))

(define/who (radical-fit who X #:hyperparameters radical-params)
  (fit who X noise-std-dev replicates angles sweeps random-state))

(define/who (radical-transform who result X) (transform who result X))

(define/who (radical-inverse-transform who result X)
  (check-result who 'radical-result radical-result? result)
  (define mixing (radical-result-mixing result))
  (check-matrix who "result: mixing" mixing)
  (reconstruct who X (matrix-transpose mixing) (radical-result-mean result)))

(define/who (radical-fit-transform who X #:hyperparameters radical-params)
  (define result (fit who X noise-std-dev replicates angles sweeps random-state))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind radical-kind
                     radical-result
                     [components float64-matrix]
                     [mixing float64-matrix]
                     [mean float64-vector]))
