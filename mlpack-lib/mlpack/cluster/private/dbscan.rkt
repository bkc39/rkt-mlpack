#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->float64
                  host-vector-memory
                  host-vector-ref
                  vector-prefix)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-length check-matrix check-positive))

(provide dbscan-fit
         dbscan-params)

(define-result dbscan-result (labels core-sample-indices))

(define-hyperparameters dbscan-params
  [eps 0.5]
  [min-samples 5])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [min-samples _int64]
   [eps _double])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-dbscan-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define/who (dbscan-fit who X #:hyperparameters dbscan-params #:sample-weight [sample-weight #f])
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (check-positive who 'eps eps)
  (check-count who 'min-samples min-samples)
  (when sample-weight
    (check-length who 'sample-weight sample-weight rows))
  (define weight (and sample-weight (host-vector->float64 sample-weight)))
  (define options (make-options rows (host-matrix-cols X) min-samples (real->double-flonum eps)))
  (define labels (blank-vector rows 'int64))
  (define core (blank-vector rows 'int64))
  (define n-core (blank-vector 1 'int64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-dbscan-fit call
                                       options
                                       (host-matrix-memory X)
                                       (and weight (host-vector-memory weight))
                                       (host-vector-memory labels)
                                       (host-vector-memory core)
                                       (host-vector-memory n-core))))
  (dbscan-result labels (vector-prefix core (host-vector-ref n-core 0))))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind dbscan-kind
                     dbscan-result
                     [labels int64-vector]
                     [core-sample-indices int64-vector]))
