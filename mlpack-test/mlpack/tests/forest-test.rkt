#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/flat-tree flat-tree->hash resolve-max-samples)
         (only-in mlpack/tree/private/forest
                  extra-trees-classifier-result-tree
                  random-forest-classifier-result-tree)
         (only-in racket/flonum ->fl fl+ fl/)
         (only-in racket/function negate)
         (only-in racket/list argmax count make-list range remove-duplicates)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/tree-oracle.rkt"
                  check-no-ties
                  check-random-thresholds
                  classifier-arrays
                  gini-impurity
                  kept
                  leaf-of
                  leaves
                  node-field
                  trees-of))

(struct model (name fit predict proba tree importances))

(define forest
  (model "random forest"
         random-forest-classifier-fit
         random-forest-classifier-predict
         random-forest-classifier-predict-proba
         random-forest-classifier-result-tree
         random-forest-classifier-result-feature-importances))

(define extra
  (model "extra trees"
         extra-trees-classifier-fit
         extra-trees-classifier-predict
         extra-trees-classifier-predict-proba
         extra-trees-classifier-result-tree
         extra-trees-classifier-result-feature-importances))

(define models (list forest extra))

(define (arrays-of m fitted)
  (flat-tree->hash ((model-tree m) fitted)))

(define (trees m fitted)
  (trees-of (arrays-of m fitted)))

(define (roots key m fitted)
  (for/list ([tree (in-list (trees m fitted))])
    (node-field tree key 0)))

(define (squares-mod n k)
  (for/list ([i (in-range n)])
    (modulo (* i i) k)))

(define (rows-of X)
  (host-matrix->list* X))

(define small (noise 300 4))
(define small-labels (squares-mod 300 5))

(define (uniform-rows rows make-row #:seed [seed 3])
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed seed)
    (list*->host-matrix (for/list ([i (in-range rows)])
                          (make-row i)))))

(test-case "a forest of one tree without bootstrap is the decision tree"
  (define X (noise 300 6))
  (define y (squares-mod 300 4))
  (define weights
    (list->host-vector (for/list ([i (in-range 300)])
                         (* 0.25 (add1 (modulo i 5))))))
  (for* ([max-features (in-list '(#f 2))]
         [sample-weight (in-list (list #f weights))]
         [settings (in-list '((gini #f 1 0) (entropy 6 3 7)))])
    (match-define (list criterion depth leaf seed) settings)
    (check-equal? (arrays-of forest
                             (random-forest-classifier-fit X
                                                           y
                                                           #:n-estimators 1
                                                           #:bootstrap #f
                                                           #:criterion criterion
                                                           #:max-depth depth
                                                           #:min-samples-leaf leaf
                                                           #:max-features max-features
                                                           #:random-state seed
                                                           #:sample-weight sample-weight))
                  (classifier-arrays (decision-tree-classifier-fit X
                                                                   y
                                                                   #:criterion criterion
                                                                   #:max-depth depth
                                                                   #:min-samples-leaf leaf
                                                                   #:max-features max-features
                                                                   #:random-state seed
                                                                   #:sample-weight sample-weight))
                  (format "~a ~a ~a" max-features (and sample-weight #t) settings))))

(test-case "shares are the mean of the trees' shares, added in their order"
  (define queries (noise 40 4 #:seed 2))
  (for ([m (in-list models)])
    (define fitted ((model-fit m) small small-labels #:n-estimators 12 #:max-depth 5))
    (define all (trees m fitted))
    (for ([row (in-list (rows-of queries))]
          [got (in-list (rows-of ((model-proba m) fitted queries)))])
      (define sums
        (for/fold ([sums (make-list 3 0.0)]) ([tree (in-list all)])
          (map fl+ sums (node-field tree 'value (leaf-of tree row)))))
      (check-equal? got (map (lambda (sum) (fl/ sum (->fl (length all)))) sums) (model-name m)))))

(test-case "a prediction is the first class of the largest mean share"
  (define queries (noise 200 4 #:seed 4))
  (for ([m (in-list models)])
    (define fitted ((model-fit m) small small-labels #:n-estimators 7 #:max-depth 2))
    (define classes '(0 1 4))
    (check-equal? ((model-predict m) fitted queries)
                  (for/list ([row (in-list (rows-of ((model-proba m) fitted queries)))])
                    (match-define (cons class _) (argmax cdr (map cons classes row)))
                    class))
    (define tied
      ((model-fit m) (list*->host-matrix '((0) (0))) '(b a) #:n-estimators 3 #:bootstrap #f))
    (check-equal? ((model-predict m) tied (list*->host-matrix '((0)))) '(a))))

(define (check-pre-order tree)
  (define (at key i)
    (node-field tree key i))
  (for ([i (in-range (length (hash-ref tree 'left)))])
    (cond
      [(= (at 'left i) -1)
       (check-equal? (list (at 'feature i) (at 'threshold i) (at 'right i)) '(-2 -2.0 -1))]
      [else
       (check-equal? (at 'left i) (add1 i))
       (check-true (> (at 'right i) (at 'left i)))
       (check-equal? (at 'n-node-samples i)
                     (+ (at 'n-node-samples (at 'left i)) (at 'n-node-samples (at 'right i))))])))

(test-case "shapes: a row of shares per query, sorted classes, and a set of trees in pre-order"
  (for ([m (in-list models)])
    (define fitted ((model-fit m) small small-labels #:n-estimators 9 #:max-depth 4))
    (define shares ((model-proba m) fitted (noise 7 4 #:seed 2)))
    (check-equal? (list (host-matrix-rows shares) (host-matrix-cols shares)) '(7 3))
    (check-equal? (length (hash-ref (arrays-of m fitted) 'starts)) 10)
    (for-each check-pre-order (trees m fitted))
    (define by-vector ((model-fit m) small (list->host-vector small-labels) #:n-estimators 3))
    (check-equal? (host-vector-dtype ((model-predict m) by-vector small)) 'int64)
    (check-equal? (length ((model-predict m) fitted small)) 300))
  (define three (noise 3 4))
  (define fitted (random-forest-classifier-fit three '(b a c) #:n-estimators 2 #:max-depth 1))
  (check-equal? (random-forest-classifier-result-classes fitted) '(a b c))
  (check-equal? (random-forest-classifier-result-n-features-in fitted) 4)
  (define et (extra-trees-classifier-fit three '(b a c) #:n-estimators 2 #:max-depth 1))
  (check-equal? (extra-trees-classifier-result-classes et) '(a b c))
  (check-equal? (extra-trees-classifier-result-n-features-in et) 4))

(test-case "fits and predictions agree on up to four threads, which 64 trees of 3000 × 6 use"
  (define X (noise 3000 6))
  (define y (squares-mod 3000 6))
  (for ([m (in-list models)])
    (check-threads-agree (lambda ()
                           (define fitted ((model-fit m) X y #:n-estimators 64))
                           (list (roots 'threshold m fitted)
                                 (rows-of ((model-proba m) fitted X))
                                 (host-vector->list ((model-importances m) fitted)))))))

(test-case "a seed repeats a forest, and each tree has its own draws"
  (for ([m (in-list models)])
    (define (grown seed #:bootstrap [bootstrap #t])
      (arrays-of m
                 ((model-fit m) small
                                small-labels
                                #:n-estimators 4
                                #:max-depth 6
                                #:bootstrap bootstrap
                                #:random-state seed)))
    (check-equal? (grown 3) (grown 3))
    (check-not-equal? (grown 0) (grown 1))
    (for ([bootstrap (in-list (if (eq? m extra)
                                  '(#t #f)
                                  '(#t)))])
      (match-define (list* first second _) (trees-of (grown 0 #:bootstrap bootstrap)))
      (check-not-equal? first second)))
  (define X (noise 300 4 #:seed 5))
  (define same
    (trees forest
           (random-forest-classifier-fit X
                                         small-labels
                                         #:n-estimators 5
                                         #:bootstrap #f
                                         #:max-features #f
                                         #:max-depth 4
                                         #:random-state 2)))
  (match-define (cons first-tree _) same)
  (check-no-ties first-tree X small-labels gini-impurity)
  (check-equal? (remove-duplicates same) (list first-tree)))

(test-case "a bootstrap weighs a row by the times it is drawn"
  (define X (noise 1000 2))
  (define y (squares-mod 1000 3))
  (define fitted (random-forest-classifier-fit X y #:max-depth 1))
  (check-equal? (remove-duplicates (roots 'weighted-n-node-samples forest fitted)) '(1000.0))
  (for* ([tree (in-list (trees forest fitted))]
         [w (in-list (hash-ref tree 'weighted-n-node-samples))])
    (check-true (integer? w)))
  (define distinct (roots 'n-node-samples forest fitted))
  (check-true (andmap (lambda (n) (<= n 1000)) distinct))
  (check-= (/ (apply + distinct) 100 1000.0) 0.632 0.005)
  (define whole (extra-trees-classifier-fit X y #:max-depth 1))
  (check-equal? (remove-duplicates (roots 'n-node-samples extra whole)) '(1000))
  (check-equal? (remove-duplicates (roots 'weighted-n-node-samples extra whole)) '(1000.0)))

(test-case "max-samples resolves as scikit-learn's does"
  (for ([given (in-list '(0.5 0.25 0.375 7 1e-9 1.0 1/3 #f))]
        [rows (in-list '(101 10 10 10 10 10 10 10))]
        [want (in-list '(50 2 4 7 1 10 3 10))])
    (check-equal? (resolve-max-samples 'test given #t rows) want (format "~a of ~a" given rows))
    (define X (noise rows 2))
    (define fitted
      (random-forest-classifier-fit X
                                    (squares-mod rows 2)
                                    #:n-estimators 1
                                    #:max-depth 1
                                    #:max-samples given))
    (check-equal? (roots 'weighted-n-node-samples forest fitted) (list (->fl want)))))

(test-case "a node draws columns until one varies"
  (define rows 200)
  (define X
    (list*->host-matrix (for/list ([i (in-range rows)])
                          (cons (- i 99.5) (make-list 99 0)))))
  (define y
    (for/list ([i (in-range rows)])
      (if (> i 99) 1 0)))
  (for ([m (in-list models)])
    (check-equal? ((model-predict m) ((model-fit m) X y #:max-features 1 #:bootstrap #f) X)
                  y
                  (model-name m))))

(test-case "a full forest predicts distinct rows back"
  (for* ([m (in-list models)]
         [max-features (in-list '(1 sqrt 0.5))])
    (define fitted
      ((model-fit m) small small-labels #:n-estimators 10 #:bootstrap #f #:max-features max-features))
    (check-equal? ((model-predict m) fitted small) small-labels)))

(test-case "every leaf of every tree holds min-samples-leaf rows"
  (define X (noise 400 4))
  (define y (squares-mod 400 3))
  (for* ([m (in-list models)]
         [leaf (in-list '(1 5 20))]
         [tree (in-list (trees m ((model-fit m) X y #:n-estimators 10 #:min-samples-leaf leaf)))]
         [node (in-list (leaves tree))])
    (check-true (>= (node-field tree 'n-node-samples node) leaf))))

(test-case "an extra tree's threshold is drawn between the node's least and greatest values"
  (define X (noise 100 3))
  (define fitted (extra-trees-classifier-fit X (squares-mod 100 3) #:n-estimators 20))
  (check-true (positive? (check-random-thresholds (trees extra fitted) (rows-of X)))))

(test-case "extra trees keep the best of their random splits"
  (define X
    (uniform-rows 200
                  (lambda (i)
                    (cons (+ (if (even? i) -1 1) (* 0.2 (random)) -0.1)
                          (for/list ([_ (in-range 5)])
                            (random))))))
  (define y
    (for/list ([i (in-range 200)])
      (modulo i 2)))
  (define fitted (extra-trees-classifier-fit X y #:max-features #f #:max-depth 1))
  (check-true (>= (count zero? (roots 'feature extra fitted)) 90)))

(test-case "of two equal columns, the one drawn first splits the root"
  (define X (uniform-rows 300 (lambda (_) (let ([x (random)]) (list x x)))))
  (define y
    (for/list ([row (in-list (rows-of X))])
      (if (> (car row) 0.5) 1 0)))
  (for ([m (in-list models)])
    (define first-column
      (count zero? (roots 'feature m ((model-fit m) X y #:max-features #f #:max-depth 1))))
    (check-true (<= 30 first-column 70) (format "~a: ~a" (model-name m) first-column))))

(test-case "weights scale trees and stand for copies of rows; a bootstrap draws from every row"
  (define (weighted w)
    (arrays-of forest
               (random-forest-classifier-fit small
                                             small-labels
                                             #:n-estimators 4
                                             #:max-depth 6
                                             #:sample-weight (list->host-vector w))))
  (define grid
    (for/list ([i (in-range 300)])
      (* 0.5 (add1 (modulo i 3)))))
  (check-equal?
   (weighted (map (lambda (w) (* 4 w)) grid))
   (hash-update (weighted grid) 'weighted-n-node-samples (lambda (ws) (map (lambda (w) (* 4 w)) ws))))
  (define (et X y w)
    (arrays-of extra
               (extra-trees-classifier-fit X
                                           y
                                           #:n-estimators 4
                                           #:max-depth 6
                                           #:sample-weight (and w (list->host-vector w)))))
  (define (dropped? i)
    (= 3 (modulo i 7)))
  (check-equal? (et small
                    small-labels
                    (for/list ([i (in-range 300)])
                      (if (dropped? i) 0.0 1.0)))
                (et (list*->host-matrix (kept (rows-of small) (negate dropped?)))
                    (kept small-labels (negate dropped?))
                    #f))
  (define counts
    (for/list ([i (in-range 300)])
      (add1 (modulo i 3))))
  (define (copied xs)
    (for*/list ([(x c) (in-parallel xs counts)]
                [_ (in-range c)])
      x))
  (check-equal?
   (hash-remove (et small small-labels (map exact->inexact counts)) 'n-node-samples)
   (hash-remove (et (list*->host-matrix (copied (rows-of small))) (copied small-labels) #f)
                'n-node-samples))
  (define X (noise 1000 2))
  (define halves
    (random-forest-classifier-fit X
                                  (squares-mod 1000 3)
                                  #:n-estimators 50
                                  #:max-depth 1
                                  #:sample-weight (list->host-vector (for/list ([i (in-range 1000)])
                                                                       (if (even? i) 1 0)))))
  (check-= (/ (apply + (roots 'weighted-n-node-samples forest halves)) 50 1000) 0.5 0.02))

(test-case "a draw of rows of weight 0 alone is drawn again"
  (define X (noise 20 2))
  (define fitted
    (random-forest-classifier-fit X
                                  (squares-mod 20 2)
                                  #:n-estimators 50
                                  #:sample-weight (list->host-vector (cons 1 (make-list 19 0)))))
  (check-true (andmap positive? (roots 'weighted-n-node-samples forest fitted)))
  (check-equal? (rows-of (random-forest-classifier-predict-proba fitted X))
                (make-list 20 '(1.0 0.0))))

(test-case "chains as deep as their rows grow one after the other on a thread"
  (define rows 6000)
  (define X (list*->host-matrix (map list (range rows))))
  (define y
    (for/list ([i (in-range rows)])
      (modulo i 2)))
  (define fitted
    (parameterize ([current-thread-count 2])
      (random-forest-classifier-fit X y #:n-estimators 2 #:bootstrap #f #:max-features #f)))
  (for ([tree (in-list (trees forest fitted))])
    (define left (list->vector (hash-ref tree 'left)))
    (define right (list->vector (hash-ref tree 'right)))
    (define depths (make-vector (vector-length left) 0))
    (for ([i (in-range (vector-length left))]
          #:unless (= (vector-ref left i) -1))
      (vector-set! depths (vector-ref left i) (add1 (vector-ref depths i)))
      (vector-set! depths (vector-ref right i) (add1 (vector-ref depths i))))
    (check-equal? (for/fold ([deepest 0]) ([d (in-vector depths)])
                    (max deepest d))
                  (sub1 rows)))
  (check-equal? (random-forest-classifier-predict fitted X) y))

(test-case "a parameter set stands for its keywords"
  (check-equal? (random-forest-classifier-params)
                '#hasheq((n-estimators . 100)
                         (criterion . gini)
                         (max-depth . #f)
                         (min-samples-leaf . 1)
                         (max-features . sqrt)
                         (bootstrap . #t)
                         (max-samples . #f)
                         (random-state . 0)))
  (check-equal? (extra-trees-classifier-params)
                (hash-set (random-forest-classifier-params) 'bootstrap #f))
  (for ([m (in-list models)]
        [params (in-list (list random-forest-classifier-params extra-trees-classifier-params))])
    (check-equal? (arrays-of m
                             ((model-fit m) small
                                            small-labels
                                            #:params (params #:n-estimators 3
                                                             #:criterion 'entropy
                                                             #:max-depth 3
                                                             #:min-samples-leaf 2
                                                             #:max-features 2
                                                             #:bootstrap #t
                                                             #:max-samples 0.5
                                                             #:random-state 4)))
                  (arrays-of m
                             ((model-fit m) small
                                            small-labels
                                            #:n-estimators 3
                                            #:criterion 'entropy
                                            #:max-depth 3
                                            #:min-samples-leaf 2
                                            #:max-features 2
                                            #:bootstrap #t
                                            #:max-samples 0.5
                                            #:random-state 4)))))

(test-case "refusals name their argument"
  (define line (list*->host-matrix (map list (range 150))))
  (define y (squares-mod 150 2))
  (define fitted (random-forest-classifier-fit line y #:n-estimators 2))
  (define (refusal message)
    (string-append "random-forest-classifier-fit: " message))
  (check-refusals
   [(refusal "X: expected a host-matrix, got 5") (random-forest-classifier-fit 5 '(a))]
   [(refusal "X: expected finite values, got +nan.0 at row 1, column 0")
    (random-forest-classifier-fit (list*->host-matrix '((0) (+nan.0))) '(a b))]
   [(refusal "y: expected 150 elements, got 3") (random-forest-classifier-fit line '(a b a))]
   [(refusal "criterion: expected one of entropy, gini, got 'log-loss")
    (random-forest-classifier-fit line y #:criterion 'log-loss)]
   [(refusal "n-estimators: expected an exact integer of at least 1, got 0")
    (random-forest-classifier-fit line y #:n-estimators 0)]
   [(refusal "max-depth: expected #f or an exact integer of at least 1, got 0")
    (random-forest-classifier-fit line y #:max-depth 0)]
   [(refusal (string-append "min-samples-leaf: expected an exact integer of at least 1, or a real "
                            "of more than 0 and less than 1, got 0"))
    (random-forest-classifier-fit line y #:min-samples-leaf 0)]
   [(refusal (string-append "max-features: expected #f, sqrt, log2, an exact integer from 1 to 1, "
                            "or a real of more than 0 and at most 1, got 2"))
    (random-forest-classifier-fit line y #:max-features 2)]
   [(refusal "bootstrap: expected a boolean, got 1")
    (random-forest-classifier-fit line y #:bootstrap 1)]
   [(refusal (string-append "max-samples: expected #f, an exact integer from 1 to 150, or a real of "
                            "more than 0 and at most 1, got 151"))
    (random-forest-classifier-fit line y #:max-samples 151)]
   [(refusal (string-append "max-samples: expected #f, an exact integer from 1 to 150, or a real of "
                            "more than 0 and at most 1, got 0"))
    (random-forest-classifier-fit line y #:max-samples 0)]
   [(refusal "max-samples: expected #f without bootstrap, got 0.5")
    (random-forest-classifier-fit line y #:bootstrap #f #:max-samples 0.5)]
   [(refusal "random-state: expected an exact integer of at least 0, got -1")
    (random-forest-classifier-fit line y #:random-state -1)]
   [(refusal "sample-weight: expected a finite sum of more than 0")
    (random-forest-classifier-fit line y #:sample-weight (list->host-vector (make-list 150 0)))]
   ["extra-trees-classifier-fit: max-samples: expected #f without bootstrap, got 0.5"
    (extra-trees-classifier-fit line y #:max-samples 0.5)]
   ["extra-trees-classifier-fit: n-estimators: expected an exact integer of at least 1, got 1.0"
    (extra-trees-classifier-fit line y #:n-estimators 1.0)]
   ["random-forest-classifier-result-classes: result: expected a random-forest-classifier-result, got 5"
    (random-forest-classifier-result-classes 5)]
   ["extra-trees-classifier-predict: result: expected an extra-trees-classifier-result, got 5"
    (extra-trees-classifier-predict 5 line)]
   ["random-forest-classifier-predict-proba: X: expected 1 columns, got 2"
    (random-forest-classifier-predict-proba fitted (list*->host-matrix '((1 2))))]))
