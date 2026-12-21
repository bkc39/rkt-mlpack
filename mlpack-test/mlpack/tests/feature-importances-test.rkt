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
         (only-in racket/flonum fl* fl+ fl- fl/ fl< fl>)
         (only-in racket/list last list-set make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise)
         (only-in "private/tree-oracle.rkt" importances-of inner-nodes node-field trees-of)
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

(define (fit m X [keywords (hasheq)] #:y [y (y-of m X)])
  (define keys (sort (hash-keys keywords) keyword<?))
  (keyword-apply (model-fit m)
                 keys
                 (map (lambda (key) (hash-ref keywords key)) keys)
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

(define tree-fits
  (append (for*/list ([criterion (in-list '(gini entropy))]
                      [weight (in-list (list #f weights))]
                      [depth (in-list '(#f 3))])
            (cons tree-classifier
                  (hasheq '#:criterion criterion '#:sample-weight weight '#:max-depth depth)))
          (for*/list ([weight (in-list (list #f weights))]
                      [depth (in-list '(#f 3))])
            (cons tree-regressor (hasheq '#:sample-weight weight '#:max-depth depth)))))

(define (forest-options m)
  (append (for*/list ([depth (in-list '(#f 4))]
                      [weight (in-list (list #f weights))])
            (hasheq '#:max-depth depth '#:sample-weight weight))
          (if (memq m (list forest-classifier forest-regressor))
              (list (hasheq '#:bootstrap #f))
              '())
          (if (model-classify? m)
              (list (hasheq '#:criterion 'entropy))
              '())))

(define forest-fits
  (for*/list ([m (in-list forests)]
              [options (in-list (forest-options m))])
    (cons m (hash-set options '#:n-estimators 12))))

(define reference-fits (append tree-fits forest-fits))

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
                     (for ([x (in-list found)])
                       (check >= x 0.0))
                     (check-= (apply + found) 1.0 1e-12))))

(test-case "a constant column gets 0"
  (define with-constant
    (list*->host-matrix (for/list ([row (in-list (host-matrix->list* small))])
                          (append row '(7.0)))))
  (for ([m (in-list models)])
    (define found (importances m (fit m with-constant #:y (y-of m small))))
    (check-equal? (last found) 0.0 (model-name m))))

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

(define tree-n-leaves
  (list decision-tree-classifier-result-n-leaves decision-tree-regressor-result-n-leaves))

(define (alternating m n)
  (match-define (list at-even at-odd)
    (if (model-classify? m)
        '(a b)
        '(0.0 1.0)))
  (for/list ([i (in-range n)])
    (if (even? i) at-even at-odd)))

(test-case "splits that lower nothing give zeros, not NaN"
  (define X (list*->host-matrix '((0 5) (0 5) (1 5) (1 5))))
  (for ([m (in-list trees)]
        [n-leaves (in-list tree-n-leaves)])
    (define fitted (fit m X #:y (alternating m 4)))
    (check-equal? (n-leaves fitted) 2 (model-name m))
    (check-equal? (importances m fitted) '(0.0 0.0) (model-name m)))
  (for ([m (in-list forests)])
    (check-equal? (importances m (fit m X (hasheq '#:bootstrap #f) #:y (alternating m 4)))
                  '(0.0 0.0)
                  (model-name m))))

(define (float-gains tree n-features)
  (define (weighted-impurity node)
    (fl* (node-field tree 'weighted-n-node-samples node) (node-field tree 'impurity node)))
  (define by-column
    (for/fold ([gains (make-list n-features 0.0)]) ([node (in-list (inner-nodes tree))])
      (define column (node-field tree 'feature node))
      (define gain
        (fl- (fl- (weighted-impurity node) (weighted-impurity (node-field tree 'left node)))
             (weighted-impurity (node-field tree 'right node))))
      (list-set gains column (fl+ (list-ref gains column) gain))))
  (define root (node-field tree 'weighted-n-node-samples 0))
  (map (lambda (gain) (fl/ gain root)) by-column))

(test-case "splits that lower only rounding error give shares of that error"
  (define X (list*->host-matrix '((0 0) (0 0) (0 1) (0 1) (1 0) (1 0) (1 1) (1 1))))
  (define (finite? x)
    (and (flonum? x) (< -inf.0 x +inf.0)))
  (define (negatives xs)
    (map (lambda (x) (fl< x 0.0)) xs))
  (for* ([case (in-list
                '((5 0.41548813293258 0.6874261173383875 0.5590220910209686 0.7656077352926157)
                  (4 0.8113921985890664 0.49824101618354477 0.30549265186825575 0.4134379786893492)
                  (3 0.49213533670738113 0.0984542885512328 0.7366322270174286 0.7467891828464694)))]
         [(m n-leaves) (in-parallel trees tree-n-leaves)])
    (match-define (cons ratio cells) case)
    (define sample-weight
      (list->host-vector (for*/list ([u (in-list cells)]
                                     [w (in-list (list u (* ratio u)))])
                           w)))
    (define fitted (fit m X (hasheq '#:sample-weight sample-weight) #:y (alternating m 8)))
    (define found (importances m fitted))
    (define gains (float-gains (arrays m fitted) 2))
    (define total
      (for/fold ([sum 0.0]) ([gain (in-list gains)])
        (fl+ sum gain)))
    (with-check-info
     (['model (model-name m)] ['case case] ['importances found] ['gains gains] ['total total])
     (check > (n-leaves fitted) 1)
     (for ([x (in-list found)])
       (check-pred finite? x))
     (cond
       [(fl> total 0.0)
        (check-= (apply + found) 1.0 1e-9)
        (check-equal? (negatives found) (negatives gains))]
       [else (check-equal? found '(0.0 0.0))]))))

(test-case "trees that gain nothing leave the others' shares whole"
  (define fitted
    (fit forest-classifier
         (list*->host-matrix '((0 0) (0 1) (1 0) (1 1) (0 0) (0 1) (1 0) (1 1)))
         (hasheq '#:n-estimators 10 '#:bootstrap #f '#:max-features 1 '#:max-depth 1)
         #:y '(a a b b a a b b)))
  (define fitted-arrays (arrays forest-classifier fitted))
  (define roots
    (for/list ([tree (in-list (trees-of fitted-arrays))])
      (node-field tree 'feature 0)))
  (with-check-info (['roots roots]) (check-not-false (memv 0 roots)) (check-not-false (memv 1 roots)))
  (check-equal? (importances forest-classifier fitted) '(1.0 0.0))
  (check-equal? (importances-of fitted-arrays 2) '(1.0 0.0)))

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
  (define (weighted m depth scale)
    (define sample-weight (list->host-vector (map (lambda (c) (* scale c 1.0)) counts)))
    (fit m small (hasheq '#:sample-weight sample-weight '#:max-depth depth)))
  (define (repeated m depth)
    (fit m
         (list*->host-matrix (copied rows))
         (hasheq '#:max-depth depth)
         #:y (copied (y-of m small))))
  (check-equal? (importances tree-classifier (weighted tree-classifier #f 1))
                (importances tree-classifier (repeated tree-classifier #f)))
  ;; Past depth 3, a node of three rows has two columns that cut off the same row: their
  ;; gains tie, and rounding picks one.
  (define by-weight (weighted tree-regressor 3 1))
  (define by-copy (repeated tree-regressor 3))
  (for ([field (in-list '(feature threshold))])
    (check-equal? (hash-ref (arrays tree-regressor by-weight) field)
                  (hash-ref (arrays tree-regressor by-copy) field)
                  (symbol->string field)))
  (check-close (importances tree-regressor by-weight) (importances tree-regressor by-copy) 1e-12)
  (for ([m (in-list trees)]
        [depth (in-list '(#f 3))])
    (check-equal? (importances m (weighted m depth 4))
                  (importances m (weighted m depth 1))
                  (model-name m))))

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
