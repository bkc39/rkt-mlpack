#lang racket/base

(require (only-in mlpack/tree/private/decision-tree-classifier decision-tree-classifier-result-tree)
         (only-in mlpack/tree/private/decision-tree-regressor decision-tree-regressor-result-tree)
         (only-in mlpack/tree/private/flat-tree flat-tree->hash)
         (only-in racket/list remove-duplicates))

(provide best-split-gain
         classifier-arrays
         chosen-split-gain
         entropy-impurity
         gini-impurity
         inner-nodes
         node-rows
         regressor-arrays
         variance-impurity)

(define (classifier-arrays result)
  (flat-tree->hash (decision-tree-classifier-result-tree result)))

(define (regressor-arrays result)
  (flat-tree->hash (decision-tree-regressor-result-tree result)))

(define (inner-nodes arrays)
  (for/list ([l (in-list (hash-ref arrays 'left))]
             [i (in-naturals)]
             #:unless (= l -1))
    i))

(define (next-node arrays node row)
  (if (<= (list-ref row (list-ref (hash-ref arrays 'feature) node))
          (list-ref (hash-ref arrays 'threshold) node))
      (list-ref (hash-ref arrays 'left) node)
      (list-ref (hash-ref arrays 'right) node)))

;; For each node, the indices of the rows, lists, that reach it, in order.
(define (node-rows arrays rows)
  (define left (list->vector (hash-ref arrays 'left)))
  (define reached (make-vector (vector-length left) '()))
  (for ([row (in-list rows)]
        [i (in-naturals)])
    (let walk ([node 0])
      (vector-set! reached node (cons i (vector-ref reached node)))
      (unless (= (vector-ref left node) -1)
        (walk (next-node arrays node row)))))
  (for/vector ([found (in-vector reached)])
    (reverse found)))

;; Impurities of (target . weight) pairs, exact where the inputs are.
(define (class-weights pairs)
  (for/fold ([sums (hash)]) ([pair (in-list pairs)])
    (hash-update sums (car pair) (lambda (w) (+ w (cdr pair))) 0)))

(define (total pairs)
  (for/sum ([pair (in-list pairs)]) (cdr pair)))

(define (gini-impurity pairs)
  (define w (total pairs))
  (- 1 (for/sum ([c (in-hash-values (class-weights pairs))]) (/ (* c c) (* w w)))))

(define (entropy-impurity pairs)
  (define w (total pairs))
  (for/sum ([c (in-hash-values (class-weights pairs))] #:when (positive? c))
           (define p (exact->inexact (/ c w)))
           (- (* p (/ (log p) (log 2))))))

(define (variance-impurity pairs)
  (define w (total pairs))
  (define mean (/ (for/sum ([pair (in-list pairs)]) (* (car pair) (cdr pair))) w))
  (/ (for/sum ([pair (in-list pairs)]) (* (cdr pair) (expt (- (car pair) mean) 2))) w))

;; The decrease of the weighted impurity: W i(node) - W_l i(left) - W_r i(right).
(define (split-gain impurity pairs left?)
  (define-values (left right)
    (for/fold ([left '()]
               [right '()])
              ([pair (in-list pairs)]
               [l? (in-list left?)])
      (if l?
          (values (cons pair left) right)
          (values left (cons pair right)))))
  (- (* (total pairs) (impurity pairs))
     (* (total left) (impurity left))
     (* (total right) (impurity right))))

;; rows: lists of exact numbers. pairs: (target . weight) for each row.
(define (best-split-gain impurity rows pairs min-leaf)
  (define n (length rows))
  (for*/fold ([best -inf.0])
             ([column (in-range (length (car rows)))]
              [cut (in-list (remove-duplicates (map (lambda (row) (list-ref row column)) rows)))])
    (define left? (map (lambda (row) (<= (list-ref row column) cut)) rows))
    (define on-left (for/sum ([l? (in-list left?)]) (if l? 1 0)))
    (if (and (>= on-left min-leaf) (>= (- n on-left) min-leaf))
        (max best (split-gain impurity pairs left?))
        best)))

(define (chosen-split-gain impurity arrays node rows pairs)
  (define column (list-ref (hash-ref arrays 'feature) node))
  (define cut (inexact->exact (list-ref (hash-ref arrays 'threshold) node)))
  (split-gain impurity pairs (map (lambda (row) (<= (list-ref row column) cut)) rows)))
