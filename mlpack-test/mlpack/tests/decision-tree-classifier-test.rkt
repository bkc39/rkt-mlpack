#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/flat-tree resolve-max-features resolve-min-samples-leaf)
         (only-in racket/flonum fl+ fl/)
         (only-in racket/function negate)
         (only-in racket/list argmax first make-list range remove-duplicates shuffle split-at)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/tree-oracle.rkt"
                  best-split-gain
                  chosen-split-gain
                  classifier-arrays
                  entropy-impurity
                  gini-impurity
                  inner-nodes
                  node-rows))

(define (grown X
               y
               #:criterion [criterion 'gini]
               #:max-depth [max-depth #f]
               #:min-samples-leaf [min-samples-leaf 1]
               #:max-features [max-features #f]
               #:random-state [random-state 0]
               #:sample-weight [sample-weight #f])
  (classifier-arrays (decision-tree-classifier-fit X
                                                   y
                                                   #:criterion criterion
                                                   #:max-depth max-depth
                                                   #:min-samples-leaf min-samples-leaf
                                                   #:max-features max-features
                                                   #:random-state random-state
                                                   #:sample-weight sample-weight)))

(define (rows-of X)
  (host-matrix->list* X))

(define (kept xs keep?)
  (for/list ([x (in-list xs)]
             [i (in-naturals)]
             #:when (keep? i))
    x))

(define (map-rows f X)
  (list*->host-matrix (map f (rows-of X))))

(define (squares-mod n k)
  (for/list ([i (in-range n)])
    (modulo (* i i) k)))

(define small (noise 300 4))
(define small-labels (squares-mod 300 5))

(test-case "two rows of two classes are split, as is the last place min-samples-leaf allows"
  (define two (decision-tree-classifier-fit (list*->host-matrix '((0) (1))) '(a b)))
  (check-equal? (decision-tree-classifier-result-n-leaves two) 2)
  (check-equal? (hash-ref (classifier-arrays two) 'threshold) '(0.5 -2.0 -2.0))
  (check-equal? (decision-tree-classifier-predict two (list*->host-matrix '((0.4) (0.6)))) '(a b))
  (define six
    (grown (list*->host-matrix '((0) (1) (2) (3) (4) (5))) '(a a a b b b) #:min-samples-leaf 3))
  (check-equal? (hash-ref six 'threshold) '(2.5 -2.0 -2.0)))

(test-case "a split that lowers no impurity is made, so XOR is learnt"
  (define X (list*->host-matrix '((0 0) (0 1) (1 0) (1 1))))
  (define fitted (decision-tree-classifier-fit X '(0 1 1 0)))
  (check-equal? (decision-tree-classifier-result-n-leaves fitted) 4)
  (check-equal? (decision-tree-classifier-predict fitted X) '(0 1 1 0)))

(test-case "a full tree predicts distinct rows back"
  (define X (noise 2000 5))
  (define y (squares-mod 2000 7))
  (check-equal? (decision-tree-classifier-predict (decision-tree-classifier-fit X y) X) y))

(test-case "predictions are labels of the kind that was fitted, and shares have a column per class"
  (define fitted (decision-tree-classifier-fit small small-labels))
  (check-equal? (decision-tree-classifier-result-classes fitted) '(0 1 4))
  (check-equal? (decision-tree-classifier-result-n-features-in fitted) 4)
  (define queries (noise 7 4 #:seed 2))
  (define shares (decision-tree-classifier-predict-proba fitted queries))
  (check-equal? (list (host-matrix-rows shares) (host-matrix-cols shares)) '(7 3))
  (check-equal? (length (decision-tree-classifier-predict fitted queries)) 7)
  (define by-vector
    (decision-tree-classifier-predict (decision-tree-classifier-fit small
                                                                    (list->host-vector small-labels))
                                      queries))
  (check-equal? (host-vector-dtype by-vector) 'int64)
  (define label (string #\z))
  (define strings
    (decision-tree-classifier-fit (list*->host-matrix '((0) (1) (2))) (list "b" label "b")))
  (string-set! label 0 #\a)
  (check-equal? (decision-tree-classifier-result-classes strings) '("b" "z"))
  (define found (decision-tree-classifier-predict strings (list*->host-matrix '((1) (2)))))
  (check-equal? found '("z" "b"))
  (check-true (andmap immutable? found)))

(define (leaf-shares arrays X y weights)
  (define reached (node-rows arrays (rows-of X)))
  (define classes (sort (remove-duplicates y) <))
  (for/list ([leaf (in-list (range (length (hash-ref arrays 'left))))]
             #:when (= -1 (list-ref (hash-ref arrays 'left) leaf)))
    (define rows (vector-ref reached leaf))
    (define (fold-weights keep?)
      (for/fold ([sum 0.0])
                ([row (in-list rows)]
                 #:when (keep? row))
        (fl+ sum (list-ref weights row))))
    (define total (fold-weights (lambda (_) #t)))
    (cons leaf
          (for/list ([class (in-list classes)])
            (fl/ (fold-weights (lambda (row) (equal? (list-ref y row) class))) total)))))

(test-case "a leaf's shares are those of the weight of its fitted rows in each class"
  (define ones (make-list 300 1.0))
  (define weights
    (for/list ([i (in-range 300)])
      (* 0.25 (add1 (modulo (* 7 i) 9)))))
  (for ([w (in-list (list ones weights))]
        [given (in-list (list #f (list->host-vector weights)))])
    (define arrays (grown small small-labels #:min-samples-leaf 7 #:sample-weight given))
    (for ([shares (in-list (leaf-shares arrays small small-labels w))])
      (check-equal? (list-ref (hash-ref arrays 'value) (car shares)) (cdr shares))))
  (define fitted (decision-tree-classifier-fit small small-labels #:max-depth 3))
  (for ([row (in-list (rows-of (decision-tree-classifier-predict-proba fitted
                                                                       (noise 50 4 #:seed 3))))])
    (check-within (apply + row) 1.0 1e-15)))

(test-case "a prediction is the first class of the largest share"
  (define fitted (decision-tree-classifier-fit small small-labels #:max-depth 2))
  (define queries (noise 200 4 #:seed 4))
  (define classes (decision-tree-classifier-result-classes fitted))
  (check-equal? (decision-tree-classifier-predict fitted queries)
                (for/list ([row (in-list (rows-of (decision-tree-classifier-predict-proba fitted
                                                                                          queries)))])
                  (list-ref classes (argmax (lambda (i) (list-ref row i)) (range (length row))))))
  (define tied
    (decision-tree-classifier-fit (list*->host-matrix '((0) (0) (1))) '(b a c) #:max-depth 1))
  (check-equal? (decision-tree-classifier-predict tied (list*->host-matrix '((0)))) '(a)))

(test-case "trees are in pre-order, and each node's counts are its children's"
  (for* ([m (in-list '(1 3 10))]
         [depth (in-list '(#f 1 2 3))])
    (define fitted
      (decision-tree-classifier-fit small small-labels #:min-samples-leaf m #:max-depth depth))
    (define arrays (classifier-arrays fitted))
    (define left (hash-ref arrays 'left))
    (define nodes (length left))
    (define (at key i)
      (list-ref (hash-ref arrays key) i))
    (check-equal? (decision-tree-classifier-result-n-leaves fitted) (/ (add1 nodes) 2))
    (check-equal? (hash-ref arrays 'starts) (list 0 nodes))
    (define depths (make-vector nodes 0))
    (for ([i (in-range nodes)])
      (cond
        [(= (at 'left i) -1)
         (check-equal? (list (at 'feature i) (at 'threshold i) (at 'right i)) '(-2 -2.0 -1))
         (check-true (>= (at 'n-node-samples i) m))]
        [else
         (define l (at 'left i))
         (define r (at 'right i))
         (check-equal? l (add1 i))
         (check-true (> r l))
         (vector-set! depths l (add1 (vector-ref depths i)))
         (vector-set! depths r (add1 (vector-ref depths i)))
         (check-equal? (at 'n-node-samples i) (+ (at 'n-node-samples l) (at 'n-node-samples r)))
         (check-equal? (at 'weighted-n-node-samples i)
                       (fl+ (at 'weighted-n-node-samples l) (at 'weighted-n-node-samples r)))]))
    (define deepest (apply max (vector->list depths)))
    (check-equal? (decision-tree-classifier-result-depth fitted) deepest)
    (when depth
      (check-equal? deepest depth))))

(test-case "a threshold is halfway between the values it separates, and never on the upper"
  (define X (map-rows (lambda (row) (map (lambda (x) (* 1e-3 (round (* 1e3 x)))) row)) small))
  (define arrays (grown X small-labels))
  (define rows (rows-of X))
  (define reached (node-rows arrays rows))
  (for ([node (in-list (inner-nodes arrays))])
    (define column (list-ref (hash-ref arrays 'feature) node))
    (define t (list-ref (hash-ref arrays 'threshold) node))
    (define values
      (for/list ([row (in-list (vector-ref reached node))])
        (list-ref (list-ref rows row) column)))
    (define a (apply max (filter (lambda (x) (<= x t)) values)))
    (define b (apply min (filter (lambda (x) (> x t)) values)))
    (define halfway (fl+ (fl/ a 2.0) (fl/ b 2.0)))
    (check-equal? t (if (= halfway b) a halfway))
    (check-true (and (<= a t) (< t b)))))

(define (check-greedy criterion impurity labels)
  (define X (noise 60 3))
  (define rows (map (lambda (row) (map inexact->exact row)) (rows-of X)))
  (define arrays (grown X labels #:criterion criterion))
  (define reached (node-rows arrays rows))
  (for ([node (in-list (inner-nodes arrays))])
    (define here (vector-ref reached node))
    (define node-rows*
      (for/list ([i (in-list here)])
        (list-ref rows i)))
    (define pairs
      (for/list ([i (in-list here)])
        (cons (list-ref labels i) 1)))
    (define best (best-split-gain impurity node-rows* pairs 1))
    (define chosen (chosen-split-gain impurity arrays node node-rows* pairs))
    (check-true (>= chosen (- best (* 1e-12 (abs best)))) (format "node ~a" node))))

(test-case "each split is the best of every column and place"
  (check-greedy 'gini gini-impurity (squares-mod 60 3))
  (check-greedy 'entropy entropy-impurity (squares-mod 60 3)))

(test-case "of equally good columns, the first wins"
  (define arrays (grown small small-labels))
  (define (with-copy X j at)
    (map-rows (lambda (row)
                (define-values (before after) (split-at row at))
                (append before (list (list-ref row j)) after))
              X))
  (check-equal? (grown (with-copy small 2 4) small-labels) arrays)
  (define inserted (grown (with-copy small 2 2) small-labels))
  (check-equal? (hash-ref inserted 'feature)
                (map (lambda (f)
                       (if (> f 2)
                           (add1 f)
                           f))
                     (hash-ref arrays 'feature)))
  (check-equal? (hash-remove inserted 'feature) (hash-remove arrays 'feature)))

(test-case "the order of the rows and the scale of a column change nothing else"
  (define arrays (grown small small-labels))
  (define order (shuffle (range 300)))
  (define rows (rows-of small))
  (check-equal? (grown (list*->host-matrix (map (lambda (i) (list-ref rows i)) order))
                       (map (lambda (i) (list-ref small-labels i)) order))
                arrays)
  (for ([k (in-list '(-3 5))])
    (define scaled
      (grown (map-rows (lambda (row) (cons (* (expt 2.0 k) (car row)) (cdr row))) small)
             small-labels))
    (check-equal? (hash-ref scaled 'threshold)
                  (for/list ([t (in-list (hash-ref arrays 'threshold))]
                             [f (in-list (hash-ref arrays 'feature))])
                    (if (= f 0)
                        (* (expt 2.0 k) t)
                        t)))
    (check-equal? (hash-remove scaled 'threshold) (hash-remove arrays 'threshold))))

(test-case "weights act as copies of rows, and a weight of 0 as no row"
  (define arrays (grown small small-labels #:max-depth 6))
  (define (weighted ws)
    (grown small small-labels #:max-depth 6 #:sample-weight (list->host-vector ws)))
  (check-equal? (weighted (make-list 300 1.0)) arrays)
  (check-equal?
   (weighted (make-list 300 4.0))
   (hash-update arrays 'weighted-n-node-samples (lambda (ws) (map (lambda (w) (* 4 w)) ws))))
  (define (dropped? i)
    (= 3 (modulo i 7)))
  (check-equal? (weighted (for/list ([i (in-range 300)])
                            (if (dropped? i) 0.0 1.0)))
                (grown (list*->host-matrix (kept (rows-of small) (negate dropped?)))
                       (kept small-labels (negate dropped?))
                       #:max-depth 6))
  (define counts
    (for/list ([i (in-range 300)])
      (add1 (modulo i 3))))
  (define (copied xs)
    (for*/list ([(x c) (in-parallel xs counts)]
                [_ (in-range c)])
      x))
  (define repeated
    (grown (list*->host-matrix (copied (rows-of small))) (copied small-labels) #:max-depth 6))
  (check-equal? (hash-remove (weighted (map exact->inexact counts)) 'n-node-samples)
                (hash-remove repeated 'n-node-samples)))

(test-case "a tree can be a single leaf"
  (define one-class (decision-tree-classifier-fit small (make-list 300 'only)))
  (check-equal? (hash-ref (classifier-arrays one-class) 'value) '((1.0)))
  (check-equal? (decision-tree-classifier-predict one-class (noise 2 4)) '(only only))
  (check-equal? (decision-tree-classifier-result-n-leaves
                 (decision-tree-classifier-fit (list*->host-matrix '((1 2))) '(a)))
                1)
  (check-equal? (decision-tree-classifier-result-n-leaves
                 (decision-tree-classifier-fit small small-labels #:min-samples-leaf (expt 2 62)))
                1)
  (check-equal? (grown small small-labels #:max-depth (expt 2 62)) (grown small small-labels)))

(define six (noise 40 6 #:seed 3))
(define six-labels (squares-mod 40 2))

(test-case "a seed draws the columns, and does nothing when every column is tried"
  (define all-columns (grown small small-labels))
  (for ([seed (in-list (list 1 7 (expt 2 40)))])
    (check-equal? (grown small small-labels #:random-state seed) all-columns))
  (check-equal? (grown six six-labels #:max-features 2 #:random-state 5)
                (grown six six-labels #:max-features 2 #:random-state 5))
  (check-true
   (>= (length (remove-duplicates
                (for/list ([seed (in-range 20)])
                  (first (hash-ref (grown six six-labels #:max-features 1 #:random-state seed)
                                   'feature)))))
       2))
  (define golden (grown six six-labels #:max-features 2 #:random-state 7))
  (check-equal? (hash-ref golden 'feature)
                '(2 5 1 2 -2 4 -2 -2 -2 0 0 5 3 2 1 -2 -2 -2 -2 5 -2 -2 -2 -2 -2))
  (check-equal? (hash-ref golden 'threshold)
                '(0.9075910010791683 0.40510890476001715
                                     0.6809830216561604
                                     0.12517392589621634
                                     -2.0
                                     0.09021083201837099
                                     -2.0
                                     -2.0
                                     -2.0
                                     0.9532121293638189
                                     0.41574824053692494
                                     0.7102784872376187
                                     0.8346567424267072
                                     0.3942895905376028
                                     0.2581290305105127
                                     -2.0
                                     -2.0
                                     -2.0
                                     -2.0
                                     0.9762967152217676
                                     -2.0
                                     -2.0
                                     -2.0
                                     -2.0
                                     -2.0)))

(test-case "max-features and min-samples-leaf resolve as scikit-learn's do"
  (for ([given (in-list '(sqrt log2 0.25 0.29 1.0 0.01 1 10))]
        [want (in-list '(3 3 2 2 10 1 1 10))])
    (check-equal? (resolve-max-features 'test given 10) want (format "~a" given)))
  (check-equal? (resolve-max-features 'test 0.29 100) 28)
  (check-equal? (resolve-min-samples-leaf 'test 0.07 100) 8)
  (define X (noise 100 3))
  (define y
    (for/list ([i (in-range 100)])
      (modulo i 3)))
  (define m (hash-ref (grown X y #:min-samples-leaf 0.07) 'n-node-samples))
  (check-true (andmap (lambda (n) (>= n 8)) m))
  (define half
    (for/list ([i (in-range 100)])
      (if (even? i) 1.0 0.0)))
  (check-equal?
   (grown X y #:min-samples-leaf 0.07 #:sample-weight (list->host-vector half))
   (grown (list*->host-matrix (kept (rows-of X) even?)) (kept y even?) #:min-samples-leaf 8)))

(test-case "fits and predictions agree on any number of threads"
  (define X (noise 3000 4))
  (define y (squares-mod 3000 6))
  (check-threads-agree (lambda ()
                         (host-matrix->list* (decision-tree-classifier-predict-proba
                                              (decision-tree-classifier-fit X y #:max-features 2)
                                              X)))))

(test-case "a chain as deep as its rows grows"
  (define rows 6000)
  (define X (list*->host-matrix (map list (range rows))))
  (define y
    (for/list ([i (in-range rows)])
      (modulo i 2)))
  (define fitted (decision-tree-classifier-fit X y))
  (check-equal? (decision-tree-classifier-result-depth fitted) (sub1 rows))
  (check-equal? (decision-tree-classifier-result-n-leaves fitted) rows)
  (check-equal? (decision-tree-classifier-predict fitted X) y))

(test-case "a parameter set stands for its keywords"
  (check-equal? (decision-tree-classifier-params)
                '#hasheq((criterion . gini)
                         (max-depth . #f)
                         (min-samples-leaf . 1)
                         (max-features . #f)
                         (random-state . 0)))
  (define params
    (decision-tree-classifier-params #:criterion 'entropy
                                     #:max-depth 3
                                     #:min-samples-leaf 2
                                     #:max-features 2))
  (check-equal? (classifier-arrays (decision-tree-classifier-fit small small-labels #:params params))
                (grown small
                       small-labels
                       #:criterion 'entropy
                       #:max-depth 3
                       #:min-samples-leaf 2
                       #:max-features 2)))

(test-case "a result holds no native memory"
  (define fitted (decision-tree-classifier-fit small small-labels))
  (define before (decision-tree-classifier-predict-proba fitted small))
  (collect-garbage)
  (collect-garbage)
  (check-equal? (host-matrix->list* (decision-tree-classifier-predict-proba fitted small))
                (host-matrix->list* before)))

(test-case "refusals name their argument"
  (define line (list*->host-matrix '((0) (1) (2) (3))))
  (define fitted (decision-tree-classifier-fit line '(a b b a)))
  (define (refusal message)
    (string-append "decision-tree-classifier-fit: " message))
  (define wide (list*->host-matrix '((0 1 2 3 4 5))))
  (check-refusals
   [(refusal "X: expected a host-matrix, got 5") (decision-tree-classifier-fit 5 '(a))]
   [(refusal "X: expected finite values, got +nan.0 at row 1, column 0")
    (decision-tree-classifier-fit (list*->host-matrix '((0) (+nan.0))) '(a b))]
   [(refusal (string-append "y: expected an int64 host-vector, or a list of exact integers, strings "
                            "or symbols, got '(1.0 2.0 2.0 1.0)"))
    (decision-tree-classifier-fit line '(1.0 2.0 2.0 1.0))]
   [(refusal "y: expected 4 elements, got 3") (decision-tree-classifier-fit line '(a b a))]
   [(refusal "criterion: expected one of entropy, gini, got 'log-loss")
    (decision-tree-classifier-fit line '(a b b a) #:criterion 'log-loss)]
   [(refusal "max-depth: expected #f or an exact integer of at least 1, got 0")
    (decision-tree-classifier-fit line '(a b b a) #:max-depth 0)]
   [(refusal (string-append "min-samples-leaf: expected an exact integer of at least 1, or a real "
                            "of more than 0 and less than 1, got 0"))
    (decision-tree-classifier-fit line '(a b b a) #:min-samples-leaf 0)]
   [(refusal (string-append "max-features: expected #f, sqrt, log2, an exact integer from 1 to 6, "
                            "or a real of more than 0 and at most 1, got 7"))
    (decision-tree-classifier-fit wide '(a) #:max-features 7)]
   [(refusal "random-state: expected an exact integer of at least 0, got -1")
    (decision-tree-classifier-fit line '(a b b a) #:random-state -1)]
   [(refusal "sample-weight: expected a host-vector, got '(1)")
    (decision-tree-classifier-fit line '(a b b a) #:sample-weight '(1))]
   [(refusal "sample-weight: expected 4 elements, got 3")
    (decision-tree-classifier-fit line '(a b b a) #:sample-weight (list->host-vector '(1 1 1)))]
   [(refusal "sample-weight: expected finite values, got +nan.0 at row 1, column 0")
    (decision-tree-classifier-fit line
                                  '(a b b a)
                                  #:sample-weight (list->host-vector '(1 +nan.0 1 1)))]
   [(refusal "sample-weight: expected values of at least 0, got -1.0 at row 1")
    (decision-tree-classifier-fit line '(a b b a) #:sample-weight (list->host-vector '(1 -1 1 1)))]
   [(refusal "sample-weight: expected a finite sum of more than 0")
    (decision-tree-classifier-fit line '(a b b a) #:sample-weight (list->host-vector '(0 0 0 0)))]
   [(refusal "sample-weight: expected a finite sum of more than 0")
    (decision-tree-classifier-fit line
                                  '(a b b a)
                                  #:sample-weight (list->host-vector '(1e308 1e308 1.0 1.0)))]
   ["decision-tree-classifier-result-depth: result: expected a decision-tree-classifier-result, got 5"
    (decision-tree-classifier-result-depth 5)]
   ["decision-tree-classifier-predict: result: expected a decision-tree-classifier-result, got 5"
    (decision-tree-classifier-predict 5 line)]
   ["decision-tree-classifier-predict-proba: X: expected 1 columns, got 2"
    (decision-tree-classifier-predict-proba fitted (list*->host-matrix '((1 2))))]
   ["decision-tree-classifier-predict: X: expected finite values, got +inf.0 at row 0, column 0"
    (decision-tree-classifier-predict fitted (list*->host-matrix '((+inf.0))))]))
