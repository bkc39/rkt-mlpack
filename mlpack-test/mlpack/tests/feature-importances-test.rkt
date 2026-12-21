#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/decision-tree-classifier decision-tree-classifier-result-tree)
         (only-in mlpack/tree/private/decision-tree-regressor decision-tree-regressor-result-tree)
         (only-in mlpack/tree/private/flat-tree flat-tree->hash)
         (only-in mlpack/tree/private/forest
                  extra-trees-classifier-result-tree
                  extra-trees-regressor-result-tree
                  random-forest-classifier-result-tree
                  random-forest-regressor-result-tree)
         (only-in racket/list make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise)
         (only-in "private/tree-oracle.rkt" importances-of node-field trees-of)
         (only-in "private/twin.rkt" check-close))

(struct model (name fit importances n-features-in tree classify?))

(define models
  (list (model "decision-tree-classifier"
               decision-tree-classifier-fit
               decision-tree-classifier-result-feature-importances
               decision-tree-classifier-result-n-features-in
               decision-tree-classifier-result-tree
               #t)
        (model "decision-tree-regressor"
               decision-tree-regressor-fit
               decision-tree-regressor-result-feature-importances
               decision-tree-regressor-result-n-features-in
               decision-tree-regressor-result-tree
               #f)
        (model "random-forest-classifier"
               random-forest-classifier-fit
               random-forest-classifier-result-feature-importances
               random-forest-classifier-result-n-features-in
               random-forest-classifier-result-tree
               #t)
        (model "extra-trees-classifier"
               extra-trees-classifier-fit
               extra-trees-classifier-result-feature-importances
               extra-trees-classifier-result-n-features-in
               extra-trees-classifier-result-tree
               #t)
        (model "random-forest-regressor"
               random-forest-regressor-fit
               random-forest-regressor-result-feature-importances
               random-forest-regressor-result-n-features-in
               random-forest-regressor-result-tree
               #f)
        (model "extra-trees-regressor"
               extra-trees-regressor-fit
               extra-trees-regressor-result-feature-importances
               extra-trees-regressor-result-n-features-in
               extra-trees-regressor-result-tree
               #f)))

(match-define (list* tree-classifier tree-regressor forests) models)
(match-define (list forest-classifier _ forest-regressor extra-regressor) forests)
(define trees (list tree-classifier tree-regressor))

(define (squares-mod n k)
  (for/list ([i (in-range n)])
    (modulo (* i i) k)))

(define (targets X)
  (for/list ([row (in-list (host-matrix->list* X))])
    (match-define (list* a b c _) row)
    (+ (* 3 a) (sin (* 9 b)) (* 0.1 c))))

(define small (noise 300 4))

(define weights
  (list->host-vector (for/list ([i (in-range 300)])
                       (* 0.25 (add1 (modulo i 5))))))

(define (y-of m X)
  (if (model-classify? m)
      (squares-mod (host-matrix-rows X) 5)
      (targets X)))

;; Fits m on X with the keywords of options, a hash; y is a list.
(define (fit m X [options (hasheq)] #:y [y (y-of m X)])
  (define keys (sort (hash-keys options) keyword<?))
  (keyword-apply (model-fit m)
                 keys
                 (map (lambda (key) (hash-ref options key)) keys)
                 (list X
                       (if (model-classify? m)
                           y
                           (list->host-vector y)))))

(define (importances m fitted)
  (host-vector->list ((model-importances m) fitted)))

(define (arrays m fitted)
  (flat-tree->hash ((model-tree m) fitted)))

(define (constant m)
  (make-list 300 (if (model-classify? m) 'only 2.5)))

(define reference-fits
  (append (for*/list ([criterion (in-list '(gini entropy))]
                      [weight (in-list (list #f weights))]
                      [depth (in-list '(#f 3))])
            (cons tree-classifier
                  (hasheq '#:criterion criterion '#:sample-weight weight '#:max-depth depth)))
          (for*/list ([weight (in-list (list #f weights))]
                      [depth (in-list '(#f 3))])
            (cons tree-regressor (hasheq '#:sample-weight weight '#:max-depth depth)))
          (for*/list ([m (in-list forests)]
                      [options (in-list (append (for*/list ([depth (in-list '(#f 4))]
                                                            [weight (in-list (list #f weights))])
                                                  (hasheq '#:max-depth depth '#:sample-weight weight))
                                                (if (memq m (list forest-classifier forest-regressor))
                                                    (list (hasheq '#:bootstrap #f))
                                                    '())
                                                (if (model-classify? m)
                                                    (list (hasheq '#:criterion 'entropy))
                                                    '())))])
            (cons m (hash-set options '#:n-estimators 12)))))

(define reference-results
  (for/list ([case (in-list reference-fits)])
    (match-define (cons m options) case)
    (list m options (fit m small options))))

(test-case "a float64 importance per column"
  (for ([m (in-list models)])
    (define fitted (fit m small))
    (define found ((model-importances m) fitted))
    (check-equal? (host-vector-length found) ((model-n-features-in m) fitted) (model-name m))
    (check-equal? (host-vector-length found) 4)
    (check-equal? (host-vector-dtype found) 'float64)))

(test-case "importances are at least 0 and sum to 1"
  (for ([result (in-list reference-results)])
    (match-define (list m options fitted) result)
    (define found (importances m fitted))
    (with-check-info (['model (model-name m)] ['options options])
                     (check-true (andmap (lambda (x) (>= x 0.0)) found))
                     (check-true (<= (abs (- (apply + found) 1.0)) 1e-12)))))

(test-case "a constant column gets 0"
  (define with-constant
    (list*->host-matrix (for/list ([row (in-list (host-matrix->list* small))])
                          (append row '(7.0)))))
  (for ([m (in-list models)])
    (define found (importances m (fit m with-constant #:y (y-of m small))))
    (check-equal? (list-ref found 4) 0.0 (model-name m))))

(test-case "a column no tree splits on gets 0"
  (for ([m (in-list trees)])
    (define fitted (fit m small (hasheq '#:max-depth 1)))
    (define root (node-field (arrays m fitted) 'feature 0))
    (check-equal? (importances m fitted)
                  (for/list ([j (in-range 4)])
                    (if (= j root) 1.0 0.0))
                  (model-name m)))
  (for ([m (in-list forests)])
    (define fitted (fit m small (hasheq '#:max-depth 1 '#:n-estimators 5)))
    (define roots
      (for/list ([tree (in-list (trees-of (arrays m fitted)))])
        (node-field tree 'feature 0)))
    (for ([x (in-list (importances m fitted))]
          [j (in-naturals)]
          #:unless (memv j roots))
      (check-equal? x 0.0 (format "~a column ~a" (model-name m) j)))))

(test-case "a single leaf gives zeros"
  (define (check-zeros m fitted n)
    (check-equal? (importances m fitted) (make-list n 0.0) (model-name m)))
  (check-zeros tree-classifier (fit tree-classifier small #:y (constant tree-classifier)) 4)
  (check-zeros tree-classifier (fit tree-classifier (list*->host-matrix '((1 2))) #:y '(a)) 2)
  (check-zeros tree-classifier (fit tree-classifier small (hasheq '#:min-samples-leaf (expt 2 62))) 4)
  (check-zeros tree-regressor (fit tree-regressor small #:y (constant tree-regressor)) 4)
  (for ([m (in-list forests)])
    (check-zeros m (fit m small (hasheq '#:n-estimators 3) #:y (constant m)) 4)))

(test-case "splits that lower nothing give zeros, not NaN"
  (define X (list*->host-matrix '((0 5) (0 5) (1 5) (1 5))))
  (define (y-for m)
    (if (model-classify? m)
        '(a b a b)
        '(0.0 1.0 0.0 1.0)))
  (for ([m (in-list trees)]
        [n-leaves (in-list (list decision-tree-classifier-result-n-leaves
                                 decision-tree-regressor-result-n-leaves))])
    (define fitted (fit m X #:y (y-for m)))
    (check-equal? (n-leaves fitted) 2 (model-name m))
    (check-equal? (importances m fitted) '(0.0 0.0) (model-name m)))
  (for ([m (in-list forests)])
    (check-equal? (importances m (fit m X (hasheq '#:bootstrap #f) #:y (y-for m)))
                  '(0.0 0.0)
                  (model-name m))))

(test-case "importances are the reference's"
  (for ([result (in-list reference-results)])
    (match-define (list m options fitted) result)
    (with-check-info
     (['model (model-name m)] ['options options])
     (check-close (importances m fitted) (importances-of (arrays m fitted) 4) 1e-12))))

(test-case "a forest of one tree without bootstrap has its decision tree's importances"
  (define X (noise 300 6))
  (for* ([max-features (in-list '(#f 2))]
         [sample-weight (in-list (list #f weights))]
         [settings (in-list '((gini #f 1 0) (entropy 6 3 7)))]
         [pair (in-list (list (list tree-classifier forest-classifier)
                              (list tree-regressor forest-regressor)))])
    (match-define (list criterion depth leaf seed) settings)
    (match-define (list tree forest) pair)
    (define options
      (hasheq '#:max-depth depth
              '#:min-samples-leaf leaf
              '#:max-features max-features
              '#:random-state seed
              '#:sample-weight sample-weight))
    (define with-criterion
      (if (model-classify? tree)
          (hash-set options '#:criterion criterion)
          options))
    (check-equal?
     (importances forest (fit forest X (hash-set* with-criterion '#:n-estimators 1 '#:bootstrap #f)))
     (importances tree (fit tree X with-criterion))
     (format "~a ~a ~a ~a" (model-name tree) max-features (and sample-weight #t) settings))))

(test-case "XOR's root column gets 0 and the other 1"
  (define X (list*->host-matrix '((0 0) (0 1) (1 0) (1 1))))
  (for ([m (in-list trees)]
        [y (in-list '((0 1 1 0) (0.0 1.0 1.0 0.0)))])
    (define fitted (fit m X #:y y))
    (define root (node-field (arrays m fitted) 'feature 0))
    (check-equal? (importances m fitted)
                  (if (= root 0)
                      '(0.0 1.0)
                      '(1.0 0.0))
                  (model-name m))))

(test-case "weights stand for copies of rows, and a power-of-two scale changes nothing"
  (define counts
    (for/list ([i (in-range 300)])
      (add1 (modulo i 2))))
  (define (copied xs)
    (for*/list ([(x c) (in-parallel xs counts)]
                [_ (in-range c)])
      x))
  (define rows (host-matrix->list* small))
  ;; A regressor's copied rows round its variances otherwise than their weights do, which
  ;; past depth 3 here picks the other of two near-equal splits.
  (for ([m (in-list trees)]
        [depth (in-list '(#f 3))])
    (define (weighted scale)
      (define sample-weight (list->host-vector (map (lambda (c) (* scale c 1.0)) counts)))
      (importances m (fit m small (hasheq '#:sample-weight sample-weight '#:max-depth depth))))
    (define repeated
      (fit m
           (list*->host-matrix (copied rows))
           (hasheq '#:max-depth depth)
           #:y (copied (y-of m small))))
    (check-equal? (weighted 1) (importances m repeated) (model-name m))
    (check-equal? (weighted 4) (weighted 1) (model-name m))))

(test-case "refusals name their argument"
  (define (refusal name expected got)
    (format "~a-result-feature-importances: result: expected ~a, got ~a" name expected got))
  (check-refusals [(refusal "decision-tree-classifier" "a decision-tree-classifier-result" 5)
                   (decision-tree-classifier-result-feature-importances 5)]
                  [(refusal "decision-tree-regressor" "a decision-tree-regressor-result" 5)
                   (decision-tree-regressor-result-feature-importances 5)]
                  [(refusal "random-forest-classifier" "a random-forest-classifier-result" 5)
                   (random-forest-classifier-result-feature-importances 5)]
                  [(refusal "extra-trees-classifier" "an extra-trees-classifier-result" 5)
                   (extra-trees-classifier-result-feature-importances 5)]
                  [(refusal "random-forest-regressor" "a random-forest-regressor-result" 5)
                   (random-forest-regressor-result-feature-importances 5)]
                  [(refusal "extra-trees-regressor" "an extra-trees-regressor-result" 5)
                   (extra-trees-regressor-result-feature-importances 5)]
                  [(refusal "random-forest-classifier"
                            "a random-forest-classifier-result"
                            "#<decision-tree-classifier-result>")
                   (random-forest-classifier-result-feature-importances (fit tree-classifier small))]
                  [(refusal "decision-tree-regressor"
                            "a decision-tree-regressor-result"
                            "#<extra-trees-regressor-result>")
                   (decision-tree-regressor-result-feature-importances
                    (fit extra-regressor small (hasheq '#:n-estimators 2)))]))
