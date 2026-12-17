#lang racket/base

(require (only-in ffi/unsafe _fun _int _pointer)
         (only-in mlpack/core/private/array
                  column->vector
                  host-matrix-rows
                  host-vector->float64
                  host-vector-length
                  host-vector?)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native define-native)
         (only-in mlpack/core/private/scalars check-length check-matrix check-result)
         (only-in "flat-tree.rkt"
                  flat-tree-n-features
                  grow-tree
                  tree-depth
                  tree-n-leaves
                  tree-values))

(provide decision-tree-regressor-fit
         decision-tree-regressor-params
         decision-tree-regressor-predict
         decision-tree-regressor-result-depth
         decision-tree-regressor-result-n-features-in
         decision-tree-regressor-result-n-leaves
         decision-tree-regressor-result-tree
         decision-tree-regressor-result?)

(struct decision-tree-regressor-result (tree))

(define-hyperparameters decision-tree-regressor-params
  [max-depth #f]
  [min-samples-leaf 1]
  [max-features #f]
  [random-state 0])

(define-native mlpackrkt-tree-regressor-fit
               (_fun #:blocking? #t _pointer _pointer _pointer _pointer _pointer _pointer _pointer
                     -> _int))

(define/who (decision-tree-regressor-fit who
                                         X
                                         y
                                         #:hyperparameters decision-tree-regressor-params
                                         #:sample-weight [sample-weight #f])
  (check-matrix who 'X X)
  (check-length who 'y y (host-matrix-rows X))
  (decision-tree-regressor-result (grow-tree who
                                             mlpackrkt-tree-regressor-fit
                                             X
                                             (host-vector->float64 y)
                                             sample-weight
                                             1
                                             0
                                             #:max-depth max-depth
                                             #:min-samples-leaf min-samples-leaf
                                             #:max-features max-features
                                             #:random-state random-state)))

(define (fitted-tree who result)
  (check-result who 'decision-tree-regressor-result decision-tree-regressor-result? result)
  (decision-tree-regressor-result-tree result))

(define/who (decision-tree-regressor-result-n-features-in who result)
  (flat-tree-n-features (fitted-tree who result)))

(define/who (decision-tree-regressor-result-depth who result) (tree-depth (fitted-tree who result)))

(define/who (decision-tree-regressor-result-n-leaves who result)
  (tree-n-leaves (fitted-tree who result)))

(define/who (decision-tree-regressor-predict who result X)
  (column->vector (tree-values who (fitted-tree who result) X)))
