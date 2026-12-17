#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/decision-tree-regressor decision-tree-regressor-result-tree)
         (only-in mlpack/tree/private/flat-tree tree-values)
         (only-in racket/flonum fl* fl+ fl/)
         (only-in racket/list make-list range)
         (only-in racket/match match match-define)
         (only-in racket/math pi)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/tree-oracle.rkt"
                  check-greedy
                  kept
                  leaves
                  node-field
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
    (match-define (list a b c) row)
    (+ (* 3 a) (sin (* 9 b)) (* 0.1 c))))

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
  (for ([leaf (in-list (leaves arrays))])
    (define-values (weighted total)
      (for/fold ([weighted 0.0]
                 [total 0.0])
                ([i (in-list (vector-ref reached leaf))])
        (values (fl+ weighted (fl* (list-ref weights i) (list-ref targets i)))
                (fl+ total (list-ref weights i)))))
    (check-equal? (node-field arrays 'value leaf) (list (fl/ weighted total)))))

(test-case "a node is a leaf where its targets are equal or their variance is at most machine epsilon"
  (define four (list*->host-matrix '((0) (1) (2) (3))))
  (check-equal? (length (hash-ref (grown four '(7 7 7 7)) 'left)) 1)
  (define far 123456789.123)
  (check-equal? (length (hash-ref (grown small (make-list 300 far)) 'left)) 1)
  (define X (noise 2000 2))
  (define stepped
    (grown X
           (for/list ([row (in-list (host-matrix->list* X))])
             (match row
               [(list a _)
                #:when (>= a 0.5)
                (+ far 1)]
               [_ far]))))
  (check-equal? (length (leaves stepped)) 2)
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
      (match-define (list a b _) row)
      (* (sqrt (* -2 (log a))) (cos (* 2 pi b)))))
  (define near (predictions small noisy small #:max-depth 6))
  (define far (predictions small (map (lambda (y) (+ 1e6 y)) noisy) small #:max-depth 6))
  (for ([a (in-list near)]
        [b (in-list far)])
    (check-within (- b 1e6) a 1e-6))
  (define arrays (grown small noisy #:max-depth 5))
  (define shifted (grown small (map (lambda (y) (+ 1e8 y)) noisy) #:max-depth 5))
  (check-equal? (hash-ref shifted 'feature) (hash-ref arrays 'feature))
  (for ([a (in-list (hash-ref arrays 'impurity))]
        [b (in-list (hash-ref shifted 'impurity))])
    (check-within b a 1e-6)))

(test-case "each split is the best of every column and place"
  (define X (noise 60 3))
  (define y
    (for/list ([i (in-range 60)])
      (modulo (* i i) 11)))
  (check-greedy (grown X (map exact->inexact y)) X y variance-impurity))

(test-case "weights act as copies of rows, and a weight of 0 as no row"
  (for ([leaf (in-list '(1 5))])
    (define arrays (grown small targets #:max-depth 6 #:min-samples-leaf leaf))
    (for ([scale (in-list (list 1.0 4.0 (expt 2.0 -40)))])
      (check-equal?
       (grown small
              targets
              #:max-depth 6
              #:min-samples-leaf leaf
              #:sample-weight (make-list 300 scale))
       (hash-update arrays 'weighted-n-node-samples (lambda (ws) (map (lambda (w) (* scale w)) ws)))
       (format "scale ~a, min-samples-leaf ~a" scale leaf))))
  (for ([dropped (in-range 0 300 7)])
    (define (kept? i)
      (not (= i dropped)))
    (check-equal? (grown small
                         targets
                         #:max-depth 6
                         #:sample-weight (for/list ([i (in-range 300)])
                                           (if (kept? i) 1.0 0.0)))
                  (grown (list*->host-matrix (kept rows kept?)) (kept targets kept?) #:max-depth 6)
                  (format "row ~a" dropped))))

(define chain-rows 4000)
(define chain
  (decision-tree-regressor-fit (list*->host-matrix (for/list ([i (in-range chain-rows)])
                                                     (list (- i))))
                               (list->host-vector (for/list ([i (in-range chain-rows)])
                                                    (exact->inexact (modulo i 2))))))

(test-case "a chain as deep as its rows grows"
  (check-equal? (decision-tree-regressor-result-depth chain) (sub1 chain-rows))
  (check-equal? (decision-tree-regressor-result-n-leaves chain) chain-rows)
  (check-equal? (host-vector->list (decision-tree-regressor-predict
                                    chain
                                    (list*->host-matrix '((0) (-1) (-2000) (-3999)))))
                '(0.0 1.0 0.0 1.0)))

(test-case "a prediction keeps its tree while it runs"
  (define tree (make-weak-box (decision-tree-regressor-result-tree chain)))
  (set! chain #f)
  (define emptied #f)
  (define watcher
    (thread (lambda ()
              (let loop ()
                (collect-garbage 'major)
                (if (weak-box-value tree)
                    (loop)
                    (set! emptied (current-inexact-monotonic-milliseconds)))))))
  (define found
    (parameterize ([current-thread-count 1])
      (tree-values 'test (weak-box-value tree) (list*->host-matrix (make-list 40000 '(-2000))))))
  (define returned (current-inexact-monotonic-milliseconds))
  (thread-wait watcher)
  (check-true (>= emptied (- returned 20)) (format "collected ~a ms early" (- returned emptied)))
  (check-equal? (host-matrix->list* found) (make-list 40000 '(0.0))))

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
