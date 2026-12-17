#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/flonum fl* fl+ fl/)
         (only-in racket/list make-list range)
         (only-in racket/math pi)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/tree-oracle.rkt"
                  best-split-gain
                  chosen-split-gain
                  inner-nodes
                  node-rows
                  regressor-arrays
                  variance-impurity))

(define (grown X
               y
               #:min-samples-leaf [min-samples-leaf 1]
               #:max-depth [max-depth #f]
               #:sample-weight [w #f])
  (regressor-arrays (decision-tree-regressor-fit X
                                                 (list->host-vector y)
                                                 #:min-samples-leaf min-samples-leaf
                                                 #:max-depth max-depth
                                                 #:sample-weight (and w (list->host-vector w)))))

(define (predictions X y X-new #:max-depth [max-depth #f])
  (host-vector->list (decision-tree-regressor-predict
                      (decision-tree-regressor-fit X (list->host-vector y) #:max-depth max-depth)
                      X-new)))

(define small (noise 300 3))
(define rows (host-matrix->list* small))
(define targets
  (for/list ([row (in-list rows)])
    (+ (* 3 (car row)) (sin (* 9 (cadr row))) (* 0.1 (caddr row)))))

(test-case "predictions are a float64 host-vector, and a full tree predicts distinct rows back"
  (define fitted (decision-tree-regressor-fit small (list->host-vector targets)))
  (define found (decision-tree-regressor-predict fitted small))
  (check-equal? (host-vector-dtype found) 'float64)
  (check-equal? (host-vector->list found) targets)
  (check-equal? (decision-tree-regressor-result-n-features-in fitted) 3)
  (check-equal? (host-vector-length (decision-tree-regressor-predict fitted (noise 9 3 #:seed 2))) 9))

(test-case "a leaf predicts the weighted mean of its rows, added in row order"
  (define weights
    (for/list ([i (in-range 300)])
      (* 0.5 (add1 (modulo (* 5 i) 7)))))
  (define arrays (grown small targets #:min-samples-leaf 9 #:sample-weight weights))
  (define reached (node-rows arrays rows))
  (for ([leaf (in-range (length (hash-ref arrays 'left)))]
        #:when (= -1 (list-ref (hash-ref arrays 'left) leaf)))
    (define-values (weighted total)
      (for/fold ([weighted 0.0]
                 [total 0.0])
                ([i (in-list (vector-ref reached leaf))])
        (values (fl+ weighted (fl* (list-ref weights i) (list-ref targets i)))
                (fl+ total (list-ref weights i)))))
    (check-equal? (list-ref (hash-ref arrays 'value) leaf) (list (fl/ weighted total)))))

(test-case "a node is a leaf where its variance is at most machine epsilon"
  (define four (list*->host-matrix '((0) (1) (2) (3))))
  (check-equal? (length (hash-ref (grown four '(7 7 7 7)) 'left)) 1)
  (check-equal? (length (hash-ref (grown four '(0 1e-9 0 1e-9)) 'left)) 1)
  (define xor (list*->host-matrix '((0 0) (0 1) (1 0) (1 1))))
  (check-equal? (decision-tree-regressor-result-n-leaves
                 (decision-tree-regressor-fit xor (list->host-vector '(0 1 1 0))))
                4)
  (check-equal?
   (predictions (list*->host-matrix '((0) (1))) '(2 5) (list*->host-matrix '((0.2) (0.8))))
   '(2.0 5.0)))

(test-case "scaling the targets by a power of two scales the values and changes nothing else"
  (define arrays (grown small targets #:max-depth 5))
  (for ([k (in-list '(-7 12))])
    (define scale (expt 2.0 k))
    (define scaled (grown small (map (lambda (y) (* scale y)) targets) #:max-depth 5))
    (check-equal? (hash-ref scaled 'value)
                  (map (lambda (row) (map (lambda (v) (* scale v)) row)) (hash-ref arrays 'value)))
    (check-equal? (hash-ref scaled 'impurity)
                  (map (lambda (v) (* scale scale v)) (hash-ref arrays 'impurity)))
    (check-equal? (hash-remove (hash-remove scaled 'value) 'impurity)
                  (hash-remove (hash-remove arrays 'value) 'impurity))))

(test-case "targets far from 0 split as those near it"
  (define noisy
    (for/list ([row (in-list rows)])
      (* (sqrt (* -2 (log (car row)))) (cos (* 2 pi (cadr row))))))
  (define near (predictions small noisy small #:max-depth 6))
  (define far (predictions small (map (lambda (y) (+ 1e6 y)) noisy) small #:max-depth 6))
  (for ([a (in-list near)]
        [b (in-list far)])
    (check-within (- b 1e6) a 1e-6)))

(test-case "each split is the best of every column and place"
  (define X (noise 60 3))
  (define exact-rows (map (lambda (row) (map inexact->exact row)) (host-matrix->list* X)))
  (define y
    (for/list ([i (in-range 60)])
      (exact->inexact (modulo (* i i) 11))))
  (define arrays (grown X y))
  (define reached (node-rows arrays exact-rows))
  (for ([node (in-list (inner-nodes arrays))])
    (define here (vector-ref reached node))
    (define node-rows*
      (for/list ([i (in-list here)])
        (list-ref exact-rows i)))
    (define pairs
      (for/list ([i (in-list here)])
        (cons (inexact->exact (list-ref y i)) 1)))
    (define best (best-split-gain variance-impurity node-rows* pairs 1))
    (check-true (>= (chosen-split-gain variance-impurity arrays node node-rows* pairs)
                    (- best (* 1e-12 (abs best))))
                (format "node ~a" node))))

(test-case "weights act as copies of rows, and a weight of 0 as no row"
  (define arrays (grown small targets #:max-depth 6))
  (check-equal? (grown small targets #:max-depth 6 #:sample-weight (make-list 300 1.0)) arrays)
  (check-equal?
   (grown small targets #:max-depth 6 #:sample-weight (make-list 300 4.0))
   (hash-update arrays 'weighted-n-node-samples (lambda (ws) (map (lambda (w) (* 4 w)) ws))))
  (define kept (remove 17 (range 300)))
  (check-equal? (grown small
                       targets
                       #:max-depth 6
                       #:sample-weight (for/list ([i (in-range 300)])
                                         (if (= i 17) 0.0 1.0)))
                (grown (list*->host-matrix (map (lambda (i) (list-ref rows i)) kept))
                       (map (lambda (i) (list-ref targets i)) kept)
                       #:max-depth 6)))

(test-case "fits and predictions agree on any number of threads"
  (define X (noise 3000 4))
  (define y (map (lambda (row) (apply + row)) (host-matrix->list* X)))
  (check-threads-agree (lambda ()
                         (host-vector->list (decision-tree-regressor-predict
                                             (decision-tree-regressor-fit X (list->host-vector y))
                                             X)))))

(test-case "a parameter set stands for its keywords"
  (check-equal?
   (decision-tree-regressor-params)
   '#hasheq((max-depth . #f) (min-samples-leaf . 1) (max-features . #f) (random-state . 0)))
  (define params (decision-tree-regressor-params #:max-depth 3 #:min-samples-leaf 4))
  (check-equal?
   (regressor-arrays (decision-tree-regressor-fit small (list->host-vector targets) #:params params))
   (grown small targets #:max-depth 3 #:min-samples-leaf 4)))

(test-case "refusals name their argument"
  (define line (list*->host-matrix '((0) (1) (2) (3))))
  (define y (list->host-vector '(1.0 2.0 3.0 4.0)))
  (define fitted (decision-tree-regressor-fit line y))
  (check-refusals
   ["decision-tree-regressor-fit: X: expected a host-matrix, got 5" (decision-tree-regressor-fit 5 y)]
   ["decision-tree-regressor-fit: y: expected a host-vector, got '(1 2 3 4)"
    (decision-tree-regressor-fit line '(1 2 3 4))]
   [(format "decision-tree-regressor-fit: y: expected a host-vector, got ~e" line)
    (decision-tree-regressor-fit line line)]
   ["decision-tree-regressor-fit: y: expected 4 elements, got 3"
    (decision-tree-regressor-fit line (list->host-vector '(1.0 2.0 3.0)))]
   ["decision-tree-regressor-fit: y: expected finite values, got +inf.0 at row 2, column 0"
    (decision-tree-regressor-fit line (list->host-vector '(1.0 2.0 +inf.0 4.0)))]
   ["decision-tree-regressor-fit: y: the values are too large for their squares"
    (decision-tree-regressor-fit line (list->host-vector '(1.0 2.0 1e300 4.0)))]
   ["decision-tree-regressor-fit: max-depth: expected #f or an exact integer of at least 1, got 1.0"
    (decision-tree-regressor-fit line y #:max-depth 1.0)]
   ["decision-tree-regressor-fit: sample-weight: expected values of at least 0, got -0.5 at row 3"
    (decision-tree-regressor-fit line y #:sample-weight (list->host-vector '(1.0 1.0 1.0 -0.5)))]
   ["decision-tree-regressor-result-n-leaves: result: expected a decision-tree-regressor-result, got 5"
    (decision-tree-regressor-result-n-leaves 5)]
   ["decision-tree-regressor-predict: X: expected 1 columns, got 2"
    (decision-tree-regressor-predict fitted (list*->host-matrix '((1 2))))]))
