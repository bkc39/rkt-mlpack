#lang racket/base

(require (only-in mlpack/core host-matrix->list*)
         (only-in mlpack/tree/private/decision-tree-classifier decision-tree-classifier-result-tree)
         (only-in mlpack/tree/private/decision-tree-regressor decision-tree-regressor-result-tree)
         (only-in mlpack/tree/private/flat-tree flat-tree->hash)
         (only-in racket/list drop last make-list remove-duplicates take)
         (only-in racket/match match-define)
         (only-in rackunit check-true))

(provide check-greedy
         check-no-ties
         check-random-thresholds
         classifier-arrays
         column-means
         entropy-impurity
         gini-impurity
         importances-of
         inner-nodes
         kept
         leaf-of
         leaves
         node-field
         node-rows
         regressor-arrays
         trees-of
         variance-impurity)

(define (classifier-arrays result)
  (flat-tree->hash (decision-tree-classifier-result-tree result)))

(define (regressor-arrays result)
  (flat-tree->hash (decision-tree-regressor-result-tree result)))

(define (node-field arrays key node)
  (list-ref (hash-ref arrays key) node))

(define (nodes-where arrays leaf?)
  (for/list ([l (in-list (hash-ref arrays 'left))]
             [i (in-naturals)]
             #:when (eq? leaf? (= l -1)))
    i))

(define (inner-nodes arrays)
  (nodes-where arrays #f))

(define (leaves arrays)
  (nodes-where arrays #t))

(define (kept xs keep?)
  (for/list ([x (in-list xs)]
             [i (in-naturals)]
             #:when (keep? i))
    x))

(define (next-node arrays node row)
  (if (<= (list-ref row (node-field arrays 'feature node)) (node-field arrays 'threshold node))
      (node-field arrays 'left node)
      (node-field arrays 'right node)))

(define (leaf-of arrays row)
  (let walk ([node 0])
    (if (= (node-field arrays 'left node) -1)
        node
        (walk (next-node arrays node row)))))

(define (trees-of arrays)
  (define starts (hash-ref arrays 'starts))
  (for/list ([from (in-list starts)]
             [to (in-list (cdr starts))])
    (for/hasheq ([(key column) (in-hash arrays)]
                 #:unless (eq? key 'starts))
      (values key (take (drop column from) (- to from))))))

(define (column-means rows)
  (apply map (lambda column (/ (apply + column) (length column))) rows))

(define (importances-of arrays n-features)
  (define (shares xs)
    (define sum (apply + xs))
    (if (positive? sum)
        (map (lambda (x) (/ x sum)) xs)
        (make-list (length xs) 0)))
  (define (of-tree tree)
    (define (weighted-impurity node)
      (* (inexact->exact (node-field tree 'weighted-n-node-samples node))
         (inexact->exact (node-field tree 'impurity node))))
    (define gains
      (for/fold ([gains (make-list n-features 0)]) ([node (in-list (inner-nodes tree))])
        (define gain
          (- (weighted-impurity node)
             (weighted-impurity (node-field tree 'left node))
             (weighted-impurity (node-field tree 'right node))))
        (define column (node-field tree 'feature node))
        (for/list ([g (in-list gains)]
                   [j (in-naturals)])
          (if (= j column)
              (+ g gain)
              g))))
    (define root (inexact->exact (node-field tree 'weighted-n-node-samples 0)))
    (shares (map (lambda (g) (/ g root)) gains)))
  (define kept-trees
    (for/list ([tree (in-list (trees-of arrays))]
               #:when (pair? (inner-nodes tree)))
      (of-tree tree)))
  (map exact->inexact
       (if (pair? kept-trees)
           (shares (column-means kept-trees))
           (make-list n-features 0))))

(define (node-rows arrays rows)
  (define reached (make-vector (length (hash-ref arrays 'left)) '()))
  (for ([row (in-list rows)]
        [i (in-naturals)])
    (let walk ([node 0])
      (vector-set! reached node (cons i (vector-ref reached node)))
      (unless (= (node-field arrays 'left node) -1)
        (walk (next-node arrays node row)))))
  (for/vector ([found (in-vector reached)])
    (reverse found)))

;; Impurities of (target . weight) pairs, exact where the inputs are. Rows are lists.
(define (class-weights pairs)
  (for/fold ([sums (hash)]) ([pair (in-list pairs)])
    (match-define (cons class weight) pair)
    (hash-update sums class (lambda (w) (+ w weight)) 0)))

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

(define (best-split-gain impurity rows pairs)
  (for*/fold ([best -inf.0])
             ([column (in-range (length (car rows)))]
              [cut (in-list (remove-duplicates (map (lambda (row) (list-ref row column)) rows)))])
    (define left? (map (lambda (row) (<= (list-ref row column) cut)) rows))
    (if (and (memq #t left?) (memq #f left?))
        (max best (split-gain impurity pairs left?))
        best)))

(define (chosen-split-gain impurity arrays node rows pairs)
  (define column (node-field arrays 'feature node))
  (define cut (inexact->exact (node-field arrays 'threshold node)))
  (split-gain impurity pairs (map (lambda (row) (<= (list-ref row column) cut)) rows)))

;; For a tree grown with min-samples-leaf 1.
(define (for-inner-nodes arrays X targets check)
  (define rows (map (lambda (row) (map inexact->exact row)) (host-matrix->list* X)))
  (define reached (node-rows arrays rows))
  (for ([node (in-list (inner-nodes arrays))])
    (define here (vector-ref reached node))
    (check node
           (map (lambda (i) (list-ref rows i)) here)
           (map (lambda (i) (cons (list-ref targets i) 1)) here))))

(define (check-greedy arrays X targets impurity)
  (for-inner-nodes arrays
                   X
                   targets
                   (lambda (node rows pairs)
                     (define best (best-split-gain impurity rows pairs))
                     (check-true (>= (chosen-split-gain impurity arrays node rows pairs)
                                     (- best (* 1e-12 (abs best))))
                                 (format "node ~a" node)))))

;; The best split of the column chosen at each node beats every other column's by more than rounding.
(define (check-no-ties arrays X targets impurity)
  (for-inner-nodes
   arrays
   X
   targets
   (lambda (node rows pairs)
     (define column (node-field arrays 'feature node))
     (define gains
       (for/list ([j (in-range (length (car rows)))])
         (best-split-gain impurity (map (lambda (row) (list (list-ref row j))) rows) pairs)))
     (define chosen (list-ref gains column))
     (check-true (for/and ([gain (in-list gains)]
                           [j (in-naturals)]
                           #:unless (= j column))
                   (< gain (- chosen (* 1e-9 (abs chosen)))))
                 (format "node ~a" node)))))

;; Each inner node's threshold lies in [least, greatest) of its rows' values,
;; with rows on both sides; returns how many are off every midpoint.
(define (check-random-thresholds trees rows)
  (define table
    (for/vector ([row (in-list rows)])
      (list->vector row)))
  (for*/sum ([tree (in-list trees)] [reached (in-value (node-rows tree rows))]
                                    [node (in-list (inner-nodes tree))])
            (define column (node-field tree 'feature node))
            (define t (node-field tree 'threshold node))
            (define xs
              (sort (for/list ([row (in-list (vector-ref reached node))])
                      (vector-ref (vector-ref table row) column))
                    <))
            (match-define (cons least (and later (app last greatest))) xs)
            (check-true (and (<= least t) (< t greatest)))
            (check-true (pair? (vector-ref reached (node-field tree 'left node))))
            (check-true (pair? (vector-ref reached (node-field tree 'right node))))
            (if (for/or ([a (in-list xs)]
                         [b (in-list later)])
                  (= t (+ (/ a 2.0) (/ b 2.0))))
                0
                1)))
