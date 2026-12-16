#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory
                  host-vector-ref)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-columns))

(provide nearest-centroids
         nearest-labels)

(define-native mlpackrkt-kmeans-predict
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _int64 _pointer _pointer
                     -> _int))

(define (nearest-centroids who centroids X)
  (check-columns who 'X X 'centroids centroids)
  (define labels (blank-vector (host-matrix-rows X) 'int64))
  (define inertia (blank-vector 1 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-kmeans-predict call
                                           (host-matrix-memory X)
                                           (host-matrix-rows X)
                                           (host-matrix-cols X)
                                           (host-matrix-memory centroids)
                                           (host-matrix-rows centroids)
                                           (host-vector-memory labels)
                                           (host-vector-memory inertia))))
  (values labels (host-vector-ref inertia 0)))

(define (nearest-labels who centroids X)
  (define-values (labels _inertia) (nearest-centroids who centroids X))
  labels)
