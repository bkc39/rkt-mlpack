#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  copy-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-matrix?
                  host-vector-memory
                  host-vector-ref)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars
                  check-columns
                  check-count
                  check-matrix
                  check-nonnegative
                  choice-code))

(provide (struct-out kmeans-result)
         kmeans-fit
         kmeans-params
         kmeans-predict
         kmeans-score
         kmeans-transform)

(struct kmeans-result (centroids labels inertia n-iter))

(define-hyperparameters kmeans-params
  [init 'k-means++]
  [n-clusters
   (if (host-matrix? init)
       (host-matrix-rows init)
       8)]
  [n-init 'auto]
  [max-iter 300]
  [tol 1e-4]
  [algorithm 'lloyd]
  [random-state 0])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-clusters _int64]
   [init _int64]
   [n-init _int64]
   [max-iter _int64]
   [algorithm _int64]
   [random-state _int64]
   [tol _double])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-kmeans-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define-native mlpackrkt-kmeans-predict
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _int64 _pointer _pointer
                     -> _int))

(define-native mlpackrkt-kmeans-transform
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _int64 _pointer -> _int))

(define init-codes (hasheq 'k-means++ 0 'random 1))

(define given-code 2)

(define algorithm-codes (hasheq 'lloyd 0 'elkan 1 'pelleg-moore 2))

(define/who (kmeans-fit who X #:hyperparameters kmeans-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define given? (host-matrix? init))
  (when given?
    (check-columns who 'init init 'X X)
    (unless (equal? n-clusters (host-matrix-rows init))
      (raise-mlpack who
                    "n-clusters: expected ~a, the rows of init, got ~e"
                    (host-matrix-rows init)
                    n-clusters)))
  (check-count who 'n-clusters n-clusters #:most rows)
  (define init-code
    (if given?
        given-code
        (choice-code who 'init init-codes init)))
  (define runs
    (if (eq? n-init 'auto)
        (if (eq? init 'random) 10 1)
        n-init))
  (check-count who 'n-init runs)
  (check-count who 'max-iter max-iter)
  (check-nonnegative who 'tol tol)
  (check-count who 'random-state random-state #:least 0)
  (define options
    (make-options rows
                  cols
                  n-clusters
                  init-code
                  runs
                  max-iter
                  (choice-code who 'algorithm algorithm-codes algorithm)
                  random-state
                  (real->double-flonum tol)))
  (define centroids
    (if given?
        (copy-matrix init)
        (blank-matrix n-clusters cols)))
  (define labels (blank-vector rows 'int64))
  (define inertia (blank-vector 1 'float64))
  (define n-iter (blank-vector 1 'int64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-kmeans-fit call
                                       options
                                       (host-matrix-memory X)
                                       (host-matrix-memory centroids)
                                       (host-vector-memory labels)
                                       (host-vector-memory inertia)
                                       (host-vector-memory n-iter))))
  (kmeans-result centroids labels (host-vector-ref inertia 0) (host-vector-ref n-iter 0)))

(define (assign who centroids X)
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

(define/who (kmeans-predict who centroids X)
  (define-values (labels _inertia) (assign who centroids X))
  labels)

(define/who (kmeans-score who centroids X)
  (define-values (_labels inertia) (assign who centroids X))
  (- inertia))

(define/who (kmeans-transform who centroids X)
  (check-columns who 'X X 'centroids centroids)
  (define distances (blank-matrix (host-matrix-rows X) (host-matrix-rows centroids)))
  (call-native who
               (lambda (call)
                 (mlpackrkt-kmeans-transform call
                                             (host-matrix-memory X)
                                             (host-matrix-rows X)
                                             (host-matrix-cols X)
                                             (host-matrix-memory centroids)
                                             (host-matrix-rows centroids)
                                             (host-matrix-memory distances))))
  distances)
