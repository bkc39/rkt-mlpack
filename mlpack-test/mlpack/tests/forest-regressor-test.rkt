#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/flat-tree flat-tree->hash)
         (only-in mlpack/tree/private/forest
                  extra-trees-regressor-result-tree
                  random-forest-regressor-result-tree)
         (only-in racket/flonum ->fl fl+ fl/)
         (only-in racket/list count make-list range remove-duplicates)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/tree-oracle.rkt"
                  check-random-thresholds
                  leaf-of
                  leaves
                  node-field
                  regressor-arrays
                  trees-of))

(struct model (name fit predict tree importances))

(define forest
  (model "random forest"
         random-forest-regressor-fit
         random-forest-regressor-predict
         random-forest-regressor-result-tree
         random-forest-regressor-result-feature-importances))

(define extra
  (model "extra trees"
         extra-trees-regressor-fit
         extra-trees-regressor-predict
         extra-trees-regressor-result-tree
         extra-trees-regressor-result-feature-importances))

(define models (list forest extra))

(define (trees m fitted)
  (trees-of (flat-tree->hash ((model-tree m) fitted))))

(define (roots key m fitted)
  (for/list ([tree (in-list (trees m fitted))])
    (node-field tree key 0)))

(define (rows-of X)
  (host-matrix->list* X))

(define (targets X)
  (list->host-vector (for/list ([row (in-list (rows-of X))])
                       (match-define (list* a b c _) row)
                       (+ (* 3 a) (sin (* 9 b)) (* 0.1 c)))))

(define small (noise 300 4))
(define small-targets (targets small))

(test-case "a forest of one tree without bootstrap is the decision tree"
  (define X (noise 300 6))
  (define y (targets X))
  (define weights
    (list->host-vector (for/list ([i (in-range 300)])
                         (* 0.25 (add1 (modulo i 5))))))
  (for* ([max-features (in-list '(#f 2))]
         [sample-weight (in-list (list #f weights))]
         [settings (in-list '((#f 1 0) (6 3 7)))])
    (match-define (list depth leaf seed) settings)
    (check-equal? (flat-tree->hash (random-forest-regressor-result-tree
                                    (random-forest-regressor-fit X
                                                                 y
                                                                 #:n-estimators 1
                                                                 #:bootstrap #f
                                                                 #:max-depth depth
                                                                 #:min-samples-leaf leaf
                                                                 #:max-features max-features
                                                                 #:random-state seed
                                                                 #:sample-weight sample-weight)))
                  (regressor-arrays (decision-tree-regressor-fit X
                                                                 y
                                                                 #:max-depth depth
                                                                 #:min-samples-leaf leaf
                                                                 #:max-features max-features
                                                                 #:random-state seed
                                                                 #:sample-weight sample-weight))
                  (format "~a ~a ~a" max-features (and sample-weight #t) settings))))

(test-case "a prediction is the mean of the trees' targets, added in their order"
  (define queries (noise 40 4 #:seed 2))
  (for ([m (in-list models)])
    (define fitted ((model-fit m) small small-targets #:n-estimators 12 #:max-depth 5))
    (define all (trees m fitted))
    (check-equal? (host-vector->list ((model-predict m) fitted queries))
                  (for/list ([row (in-list (rows-of queries))])
                    (fl/ (for/fold ([sum 0.0]) ([tree (in-list all)])
                           (fl+ sum (car (node-field tree 'value (leaf-of tree row)))))
                         (->fl (length all))))
                  (model-name m))))

(test-case "shapes: a float64 prediction per query and a set of trees"
  (for ([m (in-list models)])
    (define fitted ((model-fit m) small small-targets #:n-estimators 9 #:max-depth 4))
    (define found ((model-predict m) fitted (noise 7 4 #:seed 2)))
    (check-equal? (list (host-vector-dtype found) (host-vector-length found)) '(float64 7))
    (check-equal? (length (hash-ref (flat-tree->hash ((model-tree m) fitted)) 'starts)) 10))
  (check-equal? (random-forest-regressor-result-n-features-in
                 (random-forest-regressor-fit small small-targets #:n-estimators 1))
                4)
  (check-equal? (extra-trees-regressor-result-n-features-in
                 (extra-trees-regressor-fit small small-targets #:n-estimators 1))
                4))

(test-case "fits and predictions agree on up to four threads, which 64 trees of 3000 × 6 use"
  (define X (noise 3000 6))
  (define y (targets X))
  (for ([m (in-list models)])
    (check-threads-agree (lambda ()
                           (define fitted ((model-fit m) X y #:n-estimators 64))
                           (list (roots 'threshold m fitted)
                                 (host-vector->list ((model-predict m) fitted X))
                                 (host-vector->list ((model-importances m) fitted)))))))

(test-case "a seed repeats a forest, and each tree has its own draws"
  (for ([m (in-list models)])
    (define (grown seed #:bootstrap [bootstrap #t])
      (trees m
             ((model-fit m) small
                            small-targets
                            #:n-estimators 3
                            #:max-depth 6
                            #:bootstrap bootstrap
                            #:random-state seed)))
    (check-equal? (grown 3) (grown 3))
    (check-not-equal? (grown 0) (grown 1))
    (for ([bootstrap (in-list (if (eq? m extra)
                                  '(#t #f)
                                  '(#t)))])
      (match-define (list* first second _) (grown 0 #:bootstrap bootstrap))
      (check-not-equal? first second))))

(test-case "a bootstrap weighs a row by the times it is drawn"
  (define X (noise 1000 2))
  (define fitted (random-forest-regressor-fit X (targets (noise 1000 3)) #:max-depth 1))
  (check-equal? (remove-duplicates (roots 'weighted-n-node-samples forest fitted)) '(1000.0))
  (for* ([tree (in-list (trees forest fitted))]
         [w (in-list (hash-ref tree 'weighted-n-node-samples))])
    (check-true (integer? w)))
  (check-= (/ (apply + (roots 'n-node-samples forest fitted)) 100 1000.0) 0.632 0.005))

(test-case "a node draws columns until one varies"
  (define rows 200)
  (define X
    (list*->host-matrix (for/list ([i (in-range rows)])
                          (cons (- i 99.5) (make-list 99 0)))))
  (define y
    (for/list ([i (in-range rows)])
      (if (> i 99) 1.0 -1.0)))
  (for ([m (in-list models)])
    (define fitted ((model-fit m) X (list->host-vector y) #:max-features 1 #:bootstrap #f))
    (check-equal? (remove-duplicates (roots 'feature m fitted)) '(0) (model-name m))
    (define one
      ((model-fit m) X (list->host-vector y) #:n-estimators 1 #:max-features 1 #:bootstrap #f))
    (check-equal? (host-vector->list ((model-predict m) one X)) y)))

(test-case "a tree without bootstrap predicts distinct rows back"
  (for* ([m (in-list models)]
         [max-features (in-list '(1 sqrt 0.5))])
    (define fitted
      ((model-fit m) small small-targets #:n-estimators 1 #:bootstrap #f #:max-features max-features))
    (check-equal? (host-vector->list ((model-predict m) fitted small))
                  (host-vector->list small-targets))))

(test-case "every leaf of every tree holds min-samples-leaf rows"
  (define X (noise 400 4))
  (define y (targets X))
  (for* ([m (in-list models)]
         [leaf (in-list '(1 5 20))]
         [tree (in-list (trees m ((model-fit m) X y #:n-estimators 10 #:min-samples-leaf leaf)))]
         [node (in-list (leaves tree))])
    (check-true (>= (node-field tree 'n-node-samples node) leaf))))

(test-case "an extra tree's threshold is drawn between the node's least and greatest values"
  (define X (noise 100 3))
  (define fitted (extra-trees-regressor-fit X (targets X) #:n-estimators 20))
  (check-true (positive? (check-random-thresholds (trees extra fitted) (rows-of X)))))

(test-case "a draw of rows of weight 0 alone is drawn again"
  (define X (noise 20 2))
  (define fitted
    (random-forest-regressor-fit X
                                 (list->host-vector (cons 5 (make-list 19 1)))
                                 #:n-estimators 50
                                 #:sample-weight (list->host-vector (cons 1 (make-list 19 0)))))
  (check-true (andmap positive? (roots 'weighted-n-node-samples forest fitted)))
  (check-equal? (host-vector->list (random-forest-regressor-predict fitted X)) (make-list 20 5.0)))

(test-case "of two equal columns, the one drawn first splits the root"
  (define generator (make-pseudo-random-generator))
  (define column
    (parameterize ([current-pseudo-random-generator generator])
      (random-seed 3)
      (for/list ([_ (in-range 300)])
        (random))))
  (define X (list*->host-matrix (map (lambda (x) (list x x)) column)))
  (define y (list->host-vector (map (lambda (x) (if (> x 0.5) 1.0 0.0)) column)))
  (for ([m (in-list models)])
    (define first-column (count zero? (roots 'feature m ((model-fit m) X y #:max-depth 1))))
    (check-true (<= 30 first-column 70) (format "~a: ~a" (model-name m) first-column))))

(test-case "a parameter set stands for its keywords"
  (check-equal? (random-forest-regressor-params)
                '#hasheq((n-estimators . 100)
                         (max-depth . #f)
                         (min-samples-leaf . 1)
                         (max-features . 1.0)
                         (bootstrap . #t)
                         (max-samples . #f)
                         (random-state . 0)))
  (check-equal? (extra-trees-regressor-params)
                (hash-set (random-forest-regressor-params) 'bootstrap #f))
  (for ([m (in-list models)]
        [params (in-list (list random-forest-regressor-params extra-trees-regressor-params))])
    (define (arrays fitted)
      (flat-tree->hash ((model-tree m) fitted)))
    (check-equal? (arrays ((model-fit m) small
                                         small-targets
                                         #:params (params #:n-estimators 3
                                                          #:max-depth 3
                                                          #:min-samples-leaf 2
                                                          #:max-features 'sqrt
                                                          #:bootstrap #t
                                                          #:max-samples 0.5
                                                          #:random-state 4)))
                  (arrays ((model-fit m) small
                                         small-targets
                                         #:n-estimators 3
                                         #:max-depth 3
                                         #:min-samples-leaf 2
                                         #:max-features 'sqrt
                                         #:bootstrap #t
                                         #:max-samples 0.5
                                         #:random-state 4)))))

(test-case "targets are refused only where one tree's sum of squares would overflow"
  (define X (list*->host-matrix (map list (range 10))))
  (define y
    (list->host-vector (for/list ([i (in-range 10)])
                         (* i 1e152))))
  (for ([m (in-list models)])
    (define found (host-vector->list ((model-predict m) ((model-fit m) X y #:n-estimators 3) X)))
    (check-true (andmap (lambda (v) (< -inf.0 v +inf.0)) found) (model-name m))))

(test-case "with bootstrap, targets are refused where the heaviest row drawn every time would overflow"
  (define X (list*->host-matrix (map list (range 100))))
  (define heavy-first (list->host-vector (cons 1e6 (make-list 99 1))))
  (define (rising widest)
    (list->host-vector (for/list ([i (in-range 100)])
                         (* widest (/ i 99.0)))))
  (for ([m (in-list models)])
    (check-exn #rx"fit: y: the values are too large for their squares$"
               (lambda ()
                 ((model-fit m) X (rising 1e152) #:bootstrap #t #:sample-weight heavy-first)))
    (define fitted
      ((model-fit m) X (rising 6e151) #:bootstrap #t #:sample-weight heavy-first #:n-estimators 3))
    (define found (host-vector->list ((model-predict m) fitted X)))
    (check-true (andmap (lambda (v) (< -inf.0 v +inf.0)) found) (model-name m))))

(test-case "refusals name their argument"
  (define line (list*->host-matrix '((0) (1) (2) (3))))
  (define y (list->host-vector '(0 1 2 3)))
  (define fitted (extra-trees-regressor-fit line y #:n-estimators 2))
  (check-refusals
   ["random-forest-regressor-fit: y: expected 4 elements, got 3"
    (random-forest-regressor-fit line (list->host-vector '(1 2 3)))]
   ["random-forest-regressor-fit: n-estimators: expected an exact integer of at least 1, got 0"
    (random-forest-regressor-fit line y #:n-estimators 0)]
   ["random-forest-regressor-fit: bootstrap: expected a boolean, got 1"
    (random-forest-regressor-fit line y #:bootstrap 1)]
   [(string-append "random-forest-regressor-fit: max-samples: expected #f, an exact integer from 1 "
                   "to 4, or a real of more than 0 and at most 1, got 5")
    (random-forest-regressor-fit line y #:max-samples 5)]
   ["extra-trees-regressor-fit: max-samples: expected #f without bootstrap, got 0.5"
    (extra-trees-regressor-fit line y #:max-samples 0.5)]
   ["extra-trees-regressor-fit: y: the values are too large for their squares"
    (extra-trees-regressor-fit line (list->host-vector '(0 1 2 1e154)))]
   ["random-forest-regressor-fit: y: the values are too large for their squares"
    (random-forest-regressor-fit line (list->host-vector '(0 1 2 1e154)))]
   ["random-forest-regressor-predict: result: expected a random-forest-regressor-result, got 5"
    (random-forest-regressor-predict 5 line)]
   ["extra-trees-regressor-result-n-features-in: result: expected an extra-trees-regressor-result, got 5"
    (extra-trees-regressor-result-n-features-in 5)]
   ["extra-trees-regressor-predict: X: expected 1 columns, got 2"
    (extra-trees-regressor-predict fitted (list*->host-matrix '((1 2))))]))
