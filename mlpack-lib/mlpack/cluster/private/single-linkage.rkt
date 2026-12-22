#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-matrix check-nonnegative))

(provide (struct-out single-linkage-result)
         single-linkage-fit
         single-linkage-params)

(struct single-linkage-result (labels children distances))

(define-hyperparameters single-linkage-params
  [distance-threshold #f]
  [n-clusters (if distance-threshold #f 2)])

(define-native
 mlpackrkt-single-linkage-fit
 (_fun #:blocking? #t _pointer _pointer _int64 _int64 _int64 _double _pointer _pointer _pointer
       -> _int))

(define/who (single-linkage-fit who X #:hyperparameters single-linkage-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (unless (>= rows 2)
    (raise-mlpack who "X: expected at least 2 rows, got ~a" rows))
  (cond
    [(and n-clusters distance-threshold)
     (raise-mlpack who "n-clusters: expected #f beside a distance-threshold, got ~e" n-clusters)]
    [distance-threshold (check-nonnegative who 'distance-threshold distance-threshold)]
    [else (check-count who 'n-clusters n-clusters #:most rows)])
  (define merges (sub1 rows))
  (define labels (blank-vector rows 'int64))
  (define children (blank-matrix merges 2 'int64))
  (define distances (blank-vector merges 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-single-linkage-fit call
                                               (host-matrix-memory X)
                                               rows
                                               (host-matrix-cols X)
                                               (or n-clusters 0)
                                               (real->double-flonum (or distance-threshold 0))
                                               (host-vector-memory labels)
                                               (host-matrix-memory children)
                                               (host-vector-memory distances))))
  (single-linkage-result labels children distances))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide single-linkage-kind) ;; noqa
  (define-model-kind single-linkage-kind
                     single-linkage-result
                     [labels int64-vector]
                     [children int64-matrix]
                     [distances float64-vector]))
