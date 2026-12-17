#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer _void define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix->list*
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->float64
                  host-vector->list
                  host-vector-memory
                  host-vector-ref
                  vector->column)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model fit-native-model native-model-pointer)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-finite-matrix
                  check-length
                  check-width)
         (only-in racket/flonum ->fl fl* fl+)
         (only-in racket/list count)
         (only-in racket/match match-define)
         (only-in racket/math exact-ceiling exact-floor))

(provide flat-tree->hash
         flat-tree-n-features
         grow-tree
         resolve-max-features
         resolve-min-samples-leaf
         tree-depth
         tree-n-leaves
         tree-values)

;; The nodes in pre-order, as in mlpackrkt_tree_arrays, and value is a matrix
;; with a row per node.
(struct flat-tree
        (n-features width
                    starts
                    feature
                    threshold
                    left
                    right
                    n-node-samples
                    weighted-n-node-samples
                    impurity
                    value))

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [criterion _int64]
   [n-classes _int64]
   [max-depth _int64]
   [min-samples-leaf _int64]
   [max-features _int64]
   [random-state _int64])
  #:malloc-mode 'atomic-interior)

(define-cstruct _arrays
  ([starts _pointer]
   [feature _pointer]
   [left _pointer]
   [right _pointer]
   [n-node-samples _pointer]
   [threshold _pointer]
   [weighted-n-node-samples _pointer]
   [impurity _pointer]
   [value _pointer])
  #:malloc-mode 'atomic-interior)

(define-native mlpackrkt-trees-copy (_fun #:blocking? #t _pointer _pointer _arrays-pointer -> _int))

(define-native mlpackrkt-trees-free (_fun _pointer -> _void))

(define-native
 mlpackrkt-trees-predict
 (_fun #:blocking? #t _pointer _arrays-pointer _int64 _int64 _pointer _int64 _int64 _pointer -> _int))

(define (resolve-max-features who max-features cols)
  (cond
    [(not max-features) cols]
    [(eq? max-features 'sqrt) (max 1 (integer-sqrt cols))]
    [(eq? max-features 'log2) (max 1 (sub1 (integer-length cols)))]
    [(and (exact-integer? max-features) (<= 1 max-features cols)) max-features]
    [(and (real? max-features)
          (not (exact-integer? max-features))
          (< 0 max-features)
          (<= max-features 1))
     (max 1 (exact-floor (fl* (real->double-flonum max-features) (->fl cols))))]
    [else
     (raise-mlpack who
                   (string-append "max-features: expected #f, sqrt, log2, an exact integer from 1 "
                                  "to ~a, or a real of more than 0 and at most 1, got ~e")
                   cols
                   max-features)]))

(define (resolve-min-samples-leaf who min-samples-leaf rows)
  (cond
    [(exact-positive-integer? min-samples-leaf) min-samples-leaf]
    [(and (real? min-samples-leaf) (not (integer? min-samples-leaf)) (< 0 min-samples-leaf 1))
     (exact-ceiling (fl* (real->double-flonum min-samples-leaf) (->fl rows)))]
    [else
     (raise-mlpack who
                   (string-append "min-samples-leaf: expected an exact integer of at least 1, or a "
                                  "real of more than 0 and less than 1, got ~e")
                   min-samples-leaf)]))

(define (check-max-depth who max-depth)
  (unless (or (not max-depth) (exact-positive-integer? max-depth))
    (raise-mlpack who "max-depth: expected #f or an exact integer of at least 1, got ~e" max-depth)))

(define (sample-weight->float64 who sample-weight rows)
  (check-length who 'sample-weight sample-weight rows)
  (define weight (host-vector->float64 sample-weight))
  (check-finite-matrix who 'sample-weight (vector->column weight))
  (define total
    (for/fold ([total 0.0])
              ([w (in-list (host-vector->list weight))]
               [row (in-naturals)])
      (unless (>= w 0.0)
        (raise-mlpack who "sample-weight: expected values of at least 0, got ~a at row ~a" w row))
      (fl+ total w)))
  (unless (< 0.0 total +inf.0)
    (raise-mlpack who "sample-weight: expected a finite sum of more than 0"))
  weight)

;; Grows a tree with `fit`, mlpackrkt_tree_classifier_fit or its regressor's,
;; and copies it out of mlpack.
(define (grow-tree who
                   fit
                   X
                   y
                   sample-weight
                   width
                   criterion
                   #:max-depth max-depth
                   #:min-samples-leaf min-samples-leaf
                   #:max-features max-features
                   #:random-state random-state)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (check-max-depth who max-depth)
  (define leaf (resolve-min-samples-leaf who min-samples-leaf rows))
  (define features (resolve-max-features who max-features cols))
  (check-count who 'random-state random-state #:least 0)
  (define weight (and sample-weight (sample-weight->float64 who sample-weight rows)))
  (define options
    (make-options rows
                  cols
                  criterion
                  width
                  (min (or max-depth 0) rows)
                  (min leaf rows)
                  features
                  random-state))
  (define n-nodes (blank-vector 1 'int64))
  (define grown
    (fit-native-model who
                      mlpackrkt-trees-free
                      (* 16 rows (+ 8 width))
                      (lambda (call cell)
                        (fit call
                             options
                             (host-matrix-memory X)
                             (host-vector-memory y)
                             (and weight (host-vector-memory weight))
                             cell
                             (host-vector-memory n-nodes)))))
  (define nodes (host-vector-ref n-nodes 0))
  (define (int64s)
    (blank-vector nodes 'int64))
  (define (float64s)
    (blank-vector nodes 'float64))
  (define tree
    (flat-tree cols
               width
               (blank-vector 2 'int64)
               (int64s)
               (float64s)
               (int64s)
               (int64s)
               (int64s)
               (float64s)
               (float64s)
               (blank-matrix nodes width)))
  (define arrays (flat-tree->arrays tree))
  (call-native who (lambda (call) (mlpackrkt-trees-copy call (native-model-pointer grown) arrays)))
  tree)

(define (flat-tree->arrays tree)
  (match-define (flat-tree _ _ starts feature threshold left right n weight impurity value) tree)
  (apply make-arrays
         (append (map host-vector-memory (list starts feature left right n threshold weight impurity))
                 (list (host-matrix-memory value)))))

;; A row per row of X: the value of the leaf it reaches.
(define (tree-values who tree X)
  (check-width who 'X X (flat-tree-n-features tree))
  (define width (flat-tree-width tree))
  (define out (blank-matrix (host-matrix-rows X) width))
  (define arrays (flat-tree->arrays tree))
  (call-native who
               (lambda (call)
                 (mlpackrkt-trees-predict call
                                          arrays
                                          1
                                          width
                                          (host-matrix-memory X)
                                          (host-matrix-rows X)
                                          (host-matrix-cols X)
                                          (host-matrix-memory out))))
  out)

(define (tree-n-leaves tree)
  (count (lambda (l) (= l -1)) (host-vector->list (flat-tree-left tree))))

;; A child's index is above its parent's.
(define (tree-depth tree)
  (define left (list->vector (host-vector->list (flat-tree-left tree))))
  (define right (list->vector (host-vector->list (flat-tree-right tree))))
  (define depths (make-vector (vector-length left) 0))
  (for ([l (in-vector left)]
        [r (in-vector right)]
        [d (in-vector depths)]
        #:unless (= l -1))
    (vector-set! depths l (add1 d))
    (vector-set! depths r (add1 d)))
  (for/fold ([deepest 0]) ([d (in-vector depths)])
    (max deepest d)))

(define (flat-tree->hash tree)
  (match-define (flat-tree _ _ starts feature threshold left right n w impurity value) tree)
  (hasheq 'starts (host-vector->list starts)
          'feature (host-vector->list feature)
          'threshold (host-vector->list threshold)
          'left (host-vector->list left)
          'right (host-vector->list right)
          'n-node-samples (host-vector->list n)
          'weighted-n-node-samples (host-vector->list w)
          'impurity (host-vector->list impurity)
          'value (host-matrix->list* value)))
