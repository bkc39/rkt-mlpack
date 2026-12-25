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
         (only-in racket/list last)
         (only-in racket/match match))

(provide flat-tree-problem)

(define (offsets? bounds n)
  (and (>= (length bounds) 2)
       (zero? (car bounds))
       (= (last bounds) n)
       (for/and ([a (in-list bounds)]
                 [b (in-list (cdr bounds))])
         (< a b))))

(define (in-trees bounds)
  (in-parallel (in-naturals) (in-list bounds) (in-list (cdr bounds))))

;; Every fit pays for this pass, so it reads the memory without host-vector-ref's
;; checks: only once the arrays' types and lengths are known, and at nodes below end.
(define (at memory node)
  (ptr-ref memory _int64 node))

;; Visits each node of the tree in [root, end) once, from the root, and only if
;; they lie in pre-order, so that no walk of the tree loops or leaves it.
(define (pre-order? feature left right root end)
  (define size (- end root))
  (let walk ([stack '(0)]
             [next 0])
    (match stack
      ['() (= next size)]
      [(cons node more)
       (define l (at left (+ root node)))
       (define r (at right (+ root node)))
       (cond
         [(not (= node next)) #f]
         [(= l -1) (and (= r -1) (= (at feature (+ root node)) -2) (walk more (add1 next)))]
         [(and (= l (add1 node)) (< l r size)) (walk (list* l r more) (add1 next))]
         [else #f])])))

;; What is wrong with a flat-tree's fields, or #f.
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
  (define features (host-vector-memory feature))
  (define lefts (host-vector-memory left))
  (define rights (host-vector-memory right))
  (define (mistyped?)
    (not (equal? (append (map host-vector-dtype
                              (list starts feature left right samples threshold weights impurity))
                         (list (host-matrix-dtype value)))
                 '(int64 int64 int64 int64 int64 float64 float64 float64 float64))))
  (define (unshaped?)
    (not (and (for/and ([v (in-list (list left right samples threshold weights impurity))])
                (= (host-vector-length v) n))
              (= (host-matrix-rows value) n)
              (= (host-matrix-cols value) width))))
  (define (not-pre-order)
    (for/first ([(t root end) (in-trees bounds)]
                #:unless (pre-order? features lefts rights root end))
      t))
  (define (bad-split)
    (for*/first ([(t root end) (in-trees bounds)]
                 [node (in-range root end)]
                 #:unless (= (at lefts node) -1)
                 #:unless (< -1 (at features node) n-features))
      (format "tree ~a splits on feature ~a of ~a" t (at features node) n-features)))
  (cond
    [(< n-features 1) (format "~a features" n-features)]
    [(< width 1) (format "~a outputs" width)]
    [(mistyped?) "the arrays have the wrong element types"]
    [(not (offsets? bounds n)) "the tree offsets are not valid"]
    [(unshaped?) "the arrays have different lengths"]
    [(not-pre-order)
     =>
     (lambda (t) (format "tree ~a is not a binary tree in pre-order" t))]
    [else (bad-split)]))
