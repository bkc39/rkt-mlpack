#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory
                  host-vector-ref
                  matrix-prefix)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars
                  check-columns
                  check-count
                  check-fraction
                  check-matrix
                  check-positive)
         (only-in "nearest.rkt" nearest-labels))

(provide estimate-bandwidth
         (struct-out mean-shift-result)
         mean-shift-fit
         mean-shift-params
         mean-shift-predict)

(struct mean-shift-result (centroids labels n-iter))

(define-hyperparameters mean-shift-params
  [bandwidth #f]
  [seeds #f]
  [bin-seeding #f]
  [min-bin-freq 1]
  [cluster-all #t]
  [max-iter 300])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-seeds _int64]
   [bin-seeding _int64]
   [min-bin-freq _int64]
   [cluster-all _int64]
   [max-iter _int64]
   [bandwidth _double])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-mean-shift-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer _pointer
       -> _int))

(define-native mlpackrkt-estimate-bandwidth
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _int64 _double _int64 _pointer
                     -> _int))

(define default-quantile 0.3)

(define (bandwidth-estimate who X quantile n-samples random-state)
  (define rows (host-matrix-rows X))
  (define bandwidth (blank-vector 1 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-estimate-bandwidth call
                                               (host-matrix-memory X)
                                               rows
                                               (host-matrix-cols X)
                                               (min rows (or n-samples rows))
                                               (real->double-flonum quantile)
                                               random-state
                                               (host-vector-memory bandwidth))))
  (host-vector-ref bandwidth 0))

(define/who (estimate-bandwidth who
                                X
                                #:quantile [quantile default-quantile]
                                #:n-samples [n-samples #f]
                                #:random-state [random-state 0])
  (check-matrix who 'X X)
  (check-fraction who 'quantile quantile)
  (when n-samples
    (check-count who 'n-samples n-samples))
  (check-count who 'random-state random-state #:least 0)
  (bandwidth-estimate who X quantile n-samples random-state))

(define (default-bandwidth who X)
  (define bandwidth (bandwidth-estimate who X default-quantile #f 0))
  (when (zero? bandwidth)
    (raise-mlpack who "bandwidth: the estimate is 0, since many rows are equal; give one"))
  bandwidth)

(define/who (mean-shift-fit who X #:hyperparameters mean-shift-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (when bandwidth
    (check-positive who 'bandwidth bandwidth))
  (when seeds
    (check-columns who 'seeds seeds 'X X))
  (check-count who 'min-bin-freq min-bin-freq)
  (check-count who 'max-iter max-iter #:least 0)
  (define n-seeds
    (if seeds
        (host-matrix-rows seeds)
        rows))
  (define options
    (make-options rows
                  cols
                  n-seeds
                  (if bin-seeding 1 0)
                  min-bin-freq
                  (if cluster-all 1 0)
                  max-iter
                  (real->double-flonum (or bandwidth (default-bandwidth who X)))))
  (define centroids (blank-matrix n-seeds cols))
  (define labels (blank-vector rows 'int64))
  (define n-clusters (blank-vector 1 'int64))
  (define n-iter (blank-vector 1 'int64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-mean-shift-fit call
                                           options
                                           (host-matrix-memory X)
                                           (and seeds (host-matrix-memory seeds))
                                           (host-matrix-memory centroids)
                                           (host-vector-memory labels)
                                           (host-vector-memory n-clusters)
                                           (host-vector-memory n-iter))))
  (mean-shift-result (matrix-prefix centroids (host-vector-ref n-clusters 0))
                     labels
                     (host-vector-ref n-iter 0)))

(define/who (mean-shift-predict who centroids X) (nearest-labels who centroids X))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide mean-shift-kind) ;; noqa
  (define-model-kind mean-shift-kind
                     mean-shift-result
                     [centroids float64-matrix]
                     [labels int64-vector]
                     [n-iter count]))
