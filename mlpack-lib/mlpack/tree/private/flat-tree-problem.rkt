#lang racket/base

(require (only-in ffi/unsafe _int64 ptr-ref)
         (only-in mlpack/core/private/array
                  host-matrix-cols
                  host-matrix-dtype
                  host-matrix-rows
                  host-vector->list
                  host-vector-dtype
                  host-vector-length
                  host-vector-memory)
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in racket/list last)
         (only-in racket/match match match-define))

(provide column-dtypes
         flat-tree-problem
         in-trees
         pre-order?)

(define column-dtypes '(int64 int64 int64 int64 int64 float64 float64 float64))

(define (offsets? bounds n)
  (match bounds
    [(list* 0 _ _) (and (= (last bounds) n) (apply < bounds))]
    [_ #f]))

(define (in-trees bounds)
  (match-define (cons _ ends) bounds)
  (in-parallel (in-naturals) (in-list bounds) (in-list ends)))

;; unchecked: only after the dtypes and lengths are checked, and for nodes below end
(define ((unchecked-reader column) node)
  (ptr-ref (host-vector-memory column) _int64 node))

;; Visits each node of the tree in [root, end) once, from the root, and only if
;; they lie in pre-order, so that no walk of the tree loops or leaves it. It reads
;; only nodes in [root, end) with the readers feature, left and right.
(define (pre-order? feature left right root end)
  (define size (- end root))
  (let walk ([stack '(0)]
             [next 0])
    (match stack
      ['() (= next size)]
      [(cons node more)
       (define i (+ root node))
       (define l (left i))
       (define r (right i))
       (cond
         [(not (= node next)) #f]
         [(= l -1) (and (= r -1) (= (feature i) -2) (walk more (add1 next)))]
         [(and (= l (add1 node)) (< l r size)) (walk (list* l r more) (add1 next))]
         [else #f])])))

(define (flat-tree-problem n-features
                           width
                           starts
                           feature
                           left
                           right
                           samples
                           threshold
                           weights
                           impurity
                           value)
  (define n (host-vector-length feature))
  (define bounds (host-vector->list starts))
  (define feature-of (unchecked-reader feature))
  (define left-of (unchecked-reader left))
  (define right-of (unchecked-reader right))
  (define (mistyped?)
    (define columns (list starts feature left right samples threshold weights impurity))
    (not (and (equal? (map host-vector-dtype columns) column-dtypes)
              (eq? (host-matrix-dtype value) 'float64))))
  (define (unshaped?)
    (not (and (for/and ([v (in-list (list left right samples threshold weights impurity))])
                (= (host-vector-length v) n))
              (= (host-matrix-rows value) n)
              (= (host-matrix-cols value) width))))
  (define (not-pre-order)
    (for/first ([(t root end) (in-trees bounds)]
                #:unless (pre-order? feature-of left-of right-of root end))
      t))
  (define (bad-split)
    (for*/first ([(t root end) (in-trees bounds)]
                 [node (in-range root end)]
                 #:unless (= (left-of node) -1)
                 #:unless (< -1 (feature-of node) n-features))
      (bounded-format "tree ~a splits on feature ~a of ~e" t (feature-of node) n-features)))
  (cond
    [(not (exact-positive-integer? n-features)) (bounded-format "~e features" n-features)]
    [(not (exact-positive-integer? width)) (bounded-format "~e outputs" width)]
    [(mistyped?) "the arrays have the wrong element types"]
    [(not (offsets? bounds n)) "the tree offsets are not valid"]
    [(unshaped?) "the arrays have different lengths"]
    [(not-pre-order)
     =>
     (lambda (t) (format "tree ~a is not a binary tree in pre-order" t))]
    [else (bad-split)]))
