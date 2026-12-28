#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in ffi/unsafe _fun _int _int64 _pointer _void define-cstruct void/reference-sink)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  flvector->host-vector
                  host-matrix->list*
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->float64
                  host-vector->list
                  host-vector-length
                  host-vector-memory
                  host-vector-ref
                  vector->column)
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/define-saved define-model-record)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn problem-guard raise-mlpack)
         (only-in mlpack/core/private/labels labels-classes labels-problem)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model call-with-native-model)
         (only-in mlpack/core/private/saved unbacked-count-max)
         (only-in mlpack/core/private/scalars
                  check-boolean
                  check-count
                  check-finite-matrix
                  check-length
                  check-result
                  check-width)
         (only-in racket/flonum
                  ->fl
                  fl*
                  fl+
                  fl-
                  fl/
                  fl<
                  fl>
                  flvector-length
                  flvector-ref
                  flvector-set!
                  in-flvector
                  make-flvector)
         (only-in racket/match match-define)
         (only-in racket/math exact-ceiling exact-floor exact-round)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "flat-tree-problem.rkt" column-dtypes flat-tree-problem in-trees))

(provide check-max-depth
         copying-trees
         define-tree-accessors
         flat-tree
         flat-tree->arrays
         flat-tree->hash
         flat-tree-codec
         flat-tree-n-features
         flat-tree-starts
         flat-tree-width
         flat-tree?
         grow-tree
         labelled-tree-problem
         mlpackrkt-tree-classifier-fit
         mlpackrkt-tree-regressor-fit
         mlpackrkt-trees-free
         resolve-max-features
         resolve-max-samples
         resolve-min-samples-leaf
         tree-problem
         tree-values)

;; The nodes in pre-order, as in mlpackrkt_tree_arrays, and value is a matrix
;; with a row per node.
(struct flat-tree
        (n-features width
                    starts
                    feature
                    left
                    right
                    n-node-samples
                    threshold
                    weighted-n-node-samples
                    impurity
                    value)
  #:guard (problem-guard flat-tree-problem))

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [criterion _int64]
   [n-classes _int64]
   [max-depth _int64]
   [min-samples-leaf _int64]
   [max-features _int64]
   [random-state _int64]
   [n-estimators _int64]
   [bootstrap _int64]
   [max-samples _int64]
   [splitter _int64])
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

(define _tree-fit
  (_fun #:blocking? #t _pointer _pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define-native mlpackrkt-tree-classifier-fit _tree-fit)

(define-native mlpackrkt-tree-regressor-fit _tree-fit)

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

(define (resolve-max-samples who max-samples bootstrap rows)
  (cond
    [(not max-samples) rows]
    [(not bootstrap)
     (raise-mlpack who "max-samples: expected #f without bootstrap, got ~e" max-samples)]
    [(and (exact-integer? max-samples) (<= 1 max-samples rows)) max-samples]
    [(and (real? max-samples) (not (exact-integer? max-samples)) (< 0 max-samples) (<= max-samples 1))
     (max 1 (exact-round (fl* (real->double-flonum max-samples) (->fl rows))))]
    [else
     (raise-mlpack who
                   (string-append "max-samples: expected #f, an exact integer from 1 to ~a, or a "
                                  "real of more than 0 and at most 1, got ~e")
                   rows
                   max-samples)]))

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

(define splitter-codes (hasheq 'best 0 'random 1))

(define (grow-tree who
                   fit
                   X
                   y
                   sample-weight
                   #:width width
                   #:criterion [criterion 0]
                   #:n-estimators [n-estimators 1]
                   #:max-depth max-depth
                   #:min-samples-leaf min-samples-leaf
                   #:max-features max-features
                   #:bootstrap [bootstrap #f]
                   #:max-samples [max-samples #f]
                   #:random-state random-state
                   #:splitter [splitter 'best])
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (check-count who 'n-estimators n-estimators)
  (check-max-depth who max-depth)
  (define leaf (resolve-min-samples-leaf who min-samples-leaf rows))
  (define features (resolve-max-features who max-features cols))
  (check-boolean who 'bootstrap bootstrap)
  (define samples (resolve-max-samples who max-samples bootstrap rows))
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
                  random-state
                  n-estimators
                  (if bootstrap 1 0)
                  samples
                  (hash-ref splitter-codes splitter)))
  (define n-nodes (blank-vector 1 'int64))
  (call-with-native-model who
                          mlpackrkt-trees-free
                          (lambda (call cell)
                            (fit call
                                 options
                                 (host-matrix-memory X)
                                 (host-vector-memory y)
                                 (and weight (host-vector-memory weight))
                                 cell
                                 (host-vector-memory n-nodes)))
                          (lambda ()
                            (copying-trees (host-vector-ref n-nodes 0) cols width n-estimators))))

(define (copying-trees nodes cols width n-estimators)
  (match-define (cons starts-dtype node-dtypes) column-dtypes)
  (define columns
    (cons (blank-vector (add1 n-estimators) starts-dtype)
          (for/list ([dtype (in-list node-dtypes)])
            (blank-vector nodes dtype))))
  (define value (blank-matrix nodes width))
  (define arrays (columns->arrays columns value))
  (values (lambda () (apply flat-tree cols width (append columns (list value))))
          (lambda (call grown)
            (begin0 (mlpackrkt-trees-copy call grown arrays)
              (void/reference-sink columns value)))))

;; The addresses in the struct do not keep the columns from being collected.
(define (columns->arrays columns value)
  (apply make-arrays (append (map host-vector-memory columns) (list (host-matrix-memory value)))))

(define (flat-tree->arrays tree)
  (match-define (flat-tree _ _ starts feature left right n threshold weight impurity value) tree)
  (columns->arrays (list starts feature left right n threshold weight impurity) value))

(define (tree-values who tree X)
  (check-width who 'X X (flat-tree-n-features tree))
  (define width (flat-tree-width tree))
  (define out (blank-matrix (host-matrix-rows X) width))
  (define arrays (flat-tree->arrays tree))
  (call-native who
               (lambda (call)
                 (begin0 (mlpackrkt-trees-predict call
                                                  arrays
                                                  (sub1 (host-vector-length (flat-tree-starts tree)))
                                                  width
                                                  (host-matrix-memory X)
                                                  (host-matrix-rows X)
                                                  (host-matrix-cols X)
                                                  (host-matrix-memory out))
                   (void/reference-sink tree))))
  out)

(define (tree-n-leaves tree)
  (quotient (add1 (host-vector-length (flat-tree-left tree))) 2))

(define (tree-depth tree)
  (define left (flat-tree-left tree))
  (define right (flat-tree-right tree))
  (let depth ([node 0])
    (define l (host-vector-ref left node))
    (if (= l -1)
        0
        (add1 (max (depth l) (depth (host-vector-ref right node)))))))

(define (flvector-sum xs)
  (for/fold ([sum 0.0]) ([x (in-flvector xs)])
    (fl+ sum x)))

(define (divide! xs by)
  (for ([i (in-range (flvector-length xs))])
    (flvector-set! xs i (fl/ (flvector-ref xs i) by))))

(define (fill! xs x)
  (for ([i (in-range (flvector-length xs))])
    (flvector-set! xs i x)))

(define (shares! xs)
  (define sum (flvector-sum xs))
  (if (fl> sum 0.0)
      (divide! xs sum)
      (fill! xs 0.0)))

;; Of a finite x of more than 0. A double, which its reciprocal need not be.
(define (greatest-power-of-two-within x)
  (define exact (inexact->exact x))
  (real->double-flonum (/ (expt 2 (sub1 (integer-length (numerator exact)))) (denominator exact))))

;; scikit-learn's feature_importances_. A tree's shares are worked out for the
;; columns it splits on only, so that a forest costs its nodes and its columns
;; and not their product.
(define (tree-importances tree)
  (match-define (flat-tree n _ starts feature left right _ _ weight impurity _) tree)
  (define total (make-flvector n 0.0))
  (define (add-shares! root end)
    (define root-weight (host-vector-ref weight root))
    ;; so that no product of a weight and an impurity leaves a double's range
    (define unit
      (if (fl< 0.0 root-weight +inf.0)
          (greatest-power-of-two-within root-weight)
          1.0))
    (define (weighted-impurity node)
      (fl* (fl/ (host-vector-ref weight node) unit) (host-vector-ref impurity node)))
    (define (gain node)
      (fl- (fl- (weighted-impurity node) (weighted-impurity (+ root (host-vector-ref left node))))
           (weighted-impurity (+ root (host-vector-ref right node)))))
    (define gains (make-hasheqv))
    (for ([node (in-range root end)]
          #:unless (= (host-vector-ref left node) -1))
      (hash-update! gains (host-vector-ref feature node) (lambda (sum) (fl+ sum (gain node))) 0.0))
    (define columns (sort (hash-keys gains) <))
    (define scaled
      (for/list ([column (in-list columns)])
        (fl/ (hash-ref gains column) (fl/ root-weight unit))))
    (define sum
      (for/fold ([sum 0.0]) ([share (in-list scaled)])
        (fl+ sum share)))
    (when (fl> sum 0.0)
      (for ([column (in-list columns)]
            [share (in-list scaled)])
        (flvector-set! total column (fl+ (flvector-ref total column) (fl/ share sum))))))
  (define count
    (for/sum ([(_ root end) (in-trees (host-vector->list starts))] #:when (> (- end root) 1))
             (add-shares! root end)
             1))
  (divide! total (->fl (max count 1)))
  (shares! total)
  (flvector->host-vector total))

;; For a model's result struct, whose tree field holds a flat-tree.
(define-syntax-parse-rule (define-tree-accessors result:id
                                                 #:fitted fitted:id
                                                 #:n-features-in n-features-in:id
                                                 #:feature-importances feature-importances:id
                                                 (~optional (~seq #:depth depth:id))
                                                 (~optional (~seq #:n-leaves n-leaves:id)))
  #:with result? (format-id #'result "~a?" #'result)
  #:with result-tree (format-id #'result "~a-tree" #'result)
  (begin
    (define (fitted who v)
      (check-result who 'result result? v)
      (result-tree v))
    (define/who (n-features-in who v) (flat-tree-n-features (fitted who v)))
    (define/who (feature-importances who v) (tree-importances (fitted who v)))
    (~? (define/who (depth who v) (tree-depth (fitted who v))))
    (~? (define/who (n-leaves who v) (tree-n-leaves (fitted who v))))))

(define (flat-tree->hash tree)
  (match-define (flat-tree _ _ starts feature left right n threshold w impurity value) tree)
  (hasheq 'starts (host-vector->list starts)
          'feature (host-vector->list feature)
          'threshold (host-vector->list threshold)
          'left (host-vector->list left)
          'right (host-vector->list right)
          'n-node-samples (host-vector->list n)
          'weighted-n-node-samples (host-vector->list w)
          'impurity (host-vector->list impurity)
          'value (host-matrix->list* value)))

;; only a file can claim a feature count that no rows back
(define (saved-tree-problem n-features . fields)
  (if (> n-features unbacked-count-max)
      (format "~a features, more than ~a" n-features unbacked-count-max)
      (apply flat-tree-problem n-features fields)))

(define-model-record flat-tree-codec
                     flat-tree
                     #:problem saved-tree-problem
                     [n-features count]
                     [width count]
                     [starts int64-vector]
                     [feature int64-vector]
                     [left int64-vector]
                     [right int64-vector]
                     [n-node-samples int64-vector]
                     [threshold float64-vector]
                     [weighted-n-node-samples float64-vector]
                     [impurity float64-vector]
                     [value float64-matrix])

;; A result's trees: one tree for a decision tree, and a width of the number of
;; classes, or 1 for a regressor.
(define (tree-problem tree classes one?)
  (if (flat-tree? tree)
      (outputs-problem tree classes one?)
      (bounded-format "tree: expected a flat-tree, got ~e" tree)))

(define (labelled-tree-problem tree labels one?)
  (or (labels-problem labels) (tree-problem tree (length (labels-classes labels)) one?)))

(define (outputs-problem tree classes one?)
  (define width (flat-tree-width tree))
  (define trees (sub1 (host-vector-length (flat-tree-starts tree))))
  (cond
    [(and one? (not (= trees 1))) (format "~a trees, not 1" trees)]
    [(and classes (not (= width classes)))
     (format "the tree has ~a outputs for ~a classes" width classes)]
    [(and (not classes) (not (= width 1))) (format "the tree has ~a outputs, not 1" width)]
    [else #f]))
