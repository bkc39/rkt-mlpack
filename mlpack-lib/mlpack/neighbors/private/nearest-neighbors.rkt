#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-vector-memory
                  host-vector-ref
                  vector-slice)
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native define-native)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-matrix
                  check-nonnegative
                  check-result
                  count-problem
                  flonum-problem)
         (only-in "search.rkt"
                  fit-search-tree
                  fitted-shape-problem
                  query-count
                  ranked
                  search
                  search-tree-cols
                  search-tree-rows))

(provide nearest-neighbors-fit
         nearest-neighbors-kfurthest
         nearest-neighbors-kneighbors
         nearest-neighbors-params
         nearest-neighbors-radius-neighbors)

(define-result nearest-neighbors-result
               (tree n-samples-fit n-features-in n-neighbors radius)
               #:problem nearest-neighbors-problem
               #:public (n-samples-fit n-features-in))

(define (nearest-neighbors-problem tree n-samples-fit n-features-in n-neighbors radius)
  (cond
    [(fitted-shape-problem tree n-samples-fit n-features-in)]
    [(count-problem 'n-neighbors n-neighbors)]
    [(flonum-problem 'radius radius)]
    [(not (and (< -inf.0 radius +inf.0) (>= radius 0.0)))
     (bounded-format "radius: expected a finite real of at least 0, got ~e" radius)]
    [else #f]))

(define-hyperparameters nearest-neighbors-params
  [n-neighbors 5]
  [radius 1.0]
  [metric 'euclidean])

(define-native mlpackrkt-neighbors-count-within
               (_fun #:blocking? #t _pointer _pointer _pointer _int64 _double _pointer -> _int))

(define-native
 mlpackrkt-neighbors-within
 (_fun #:blocking? #t _pointer _pointer _pointer _int64 _double _pointer _pointer _pointer -> _int))

(define/who (nearest-neighbors-fit who X #:hyperparameters nearest-neighbors-params)
  (check-matrix who 'X X)
  (check-count who 'n-neighbors n-neighbors)
  (check-nonnegative who 'radius radius)
  (define tree (fit-search-tree who X metric))
  (define rows (search-tree-rows tree))
  (define cols (search-tree-cols tree))
  (define limit (real->double-flonum radius))
  (check-fields who nearest-neighbors-problem tree rows cols n-neighbors limit)
  (nearest-neighbors-result tree rows cols n-neighbors limit))

(define (fitted-tree who result)
  (check-result who 'nearest-neighbors-result nearest-neighbors-result? result)
  (nearest-neighbors-result-tree result))

(define (ranked-rows who result X n-neighbors #:furthest? furthest?)
  (define tree (fitted-tree who result))
  (define k (or n-neighbors (nearest-neighbors-result-n-neighbors result)))
  (ranked who tree X k #:furthest? furthest?))

(define/who (nearest-neighbors-kneighbors who result [X #f] #:n-neighbors [n-neighbors #f])
  (ranked-rows who result X n-neighbors #:furthest? #f))

(define/who (nearest-neighbors-kfurthest who result [X #f] #:n-neighbors [n-neighbors #f])
  (ranked-rows who result X n-neighbors #:furthest? #t))

(define/who (nearest-neighbors-radius-neighbors who result [X #f] #:radius [radius #f])
  (define tree (fitted-tree who result))
  (define rows (query-count who tree X))
  (define limit (or radius (nearest-neighbors-result-radius result)))
  (check-nonnegative who 'radius limit)
  (define starts (blank-vector (add1 rows) 'int64))
  (define (search-within entry . results)
    (apply search
           who
           tree
           X
           entry
           rows
           (real->double-flonum limit)
           (host-vector-memory starts)
           (map host-vector-memory results)))
  (search-within mlpackrkt-neighbors-count-within)
  (define total (host-vector-ref starts rows))
  (define distances (blank-vector total 'float64))
  (define indices (blank-vector total 'int64))
  (search-within mlpackrkt-neighbors-within distances indices)
  (define (by-row found)
    (for/vector #:length rows
                ([row (in-range rows)])
      (define start (host-vector-ref starts row))
      (vector-slice found start (- (host-vector-ref starts (add1 row)) start))))
  (values (by-row distances) (by-row indices)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in "search.rkt" search-tree-codec))
  (provide nearest-neighbors-result)
  (define-model-kind nearest-neighbors-kind
                     nearest-neighbors-result
                     #:problem nearest-neighbors-problem
                     [tree (codec search-tree-codec)]
                     [n-samples-fit count]
                     [n-features-in count]
                     [n-neighbors count]
                     [radius flonum]))
