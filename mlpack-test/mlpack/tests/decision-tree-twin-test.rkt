#lang racket/base

(require (only-in json json-null)
         mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/flat-tree resolve-max-features resolve-min-samples-leaf)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/tree-oracle.rkt" classifier-arrays regressor-arrays)
         (only-in "private/twin.rkt"
                  ask-one
                  ask-twin
                  check-close
                  check-defaults
                  check-twin
                  test-twin))

(define-runtime-path decision_tree.py "python/decision_tree.py")

(define (tree-request data
                      task
                      criterion
                      #:max-depth [max-depth #f]
                      #:leaf [leaf 1]
                      #:weights [weights "none"])
  (hasheq 'ask "tree"
          'data data
          'task task
          'criterion criterion
          'max_depth (or max-depth (json-null))
          'min_samples_leaf leaf
          'weights weights))

;; On these, scikit-learn's best split beats the next by more than rounding:
;; unweighted and unbounded, the line and the wide rows have nodes where two splits tie.
(define decided
  (for*/list ([data (in-list '("line" "wide"))]
              [weights (in-list '("none" "grid"))]
              [shape (in-list '((3 1) (3 20) (#f 5)))]
              [criterion (in-list '("gini" "entropy" "squared_error"))]
              #:unless (member (list data weights shape criterion)
                               '(("line" "none" (#f 5) "gini") ("line" "none" (#f 5) "entropy")
                                                               ("line" "none" (3 20) "entropy")
                                                               ("wide" "none" (#f 5) "gini")
                                                               ("wide" "none" (#f 5) "entropy"))))
    (match-define (list depth leaf) shape)
    (tree-request data
                  (if (equal? criterion "squared_error") "regress" "classify")
                  criterion
                  #:max-depth depth
                  #:leaf leaf
                  #:weights weights)))

(define (rows-and-labels request)
  (ask-one decision_tree.py (hash-set request 'ask "rows_and_labels")))

(define (fit-ours request data)
  (match-define (hash* ['X X] ['y y] ['weights weights]) data)
  (match-define (hash* ['task task]
                       ['criterion criterion]
                       ['max_depth depth]
                       ['min_samples_leaf leaf])
    request)
  (define matrix (list*->host-matrix X))
  (define sample-weight (and (list? weights) (list->host-vector weights #:dtype 'float64)))
  (if (equal? task "classify")
      (decision-tree-classifier-fit matrix
                                    y
                                    #:criterion (string->symbol criterion)
                                    #:max-depth (and (number? depth) depth)
                                    #:min-samples-leaf leaf
                                    #:sample-weight sample-weight)
      (decision-tree-regressor-fit matrix
                                   (list->host-vector y #:dtype 'float64)
                                   #:max-depth (and (number? depth) depth)
                                   #:min-samples-leaf leaf
                                   #:sample-weight sample-weight)))

(define (check-within-root ours theirs)
  (match-define (cons root _) theirs)
  (check-close ours theirs (* 1e-12 (max 1.0 (abs root)))))

(test-twin "where no two splits tie, the trees are scikit-learn's"
  (check-twin
   decision_tree.py
   decided
   (lambda (request theirs)
     (define data (rows-and-labels request))
     (define classify? (equal? (hash-ref request 'task) "classify"))
     (define fitted (fit-ours request data))
     (define arrays ((if classify? classifier-arrays regressor-arrays) fitted))
     (check-true (hash-ref theirs 'margin))
     (check-equal? (hash-ref arrays 'feature) (hash-ref theirs 'feature))
     (check-equal? (hash-ref arrays 'left) (hash-ref theirs 'children_left))
     (check-equal? (hash-ref arrays 'right) (hash-ref theirs 'children_right))
     (check-equal? (hash-ref arrays 'n-node-samples) (hash-ref theirs 'n_node_samples))
     (check-equal? (hash-ref arrays 'threshold) (map exact->inexact (hash-ref theirs 'threshold)))
     (for ([ours (in-list '(weighted-n-node-samples impurity))]
           [key (in-list '(weighted_n_node_samples impurity))])
       (check-within-root (hash-ref arrays ours) (map exact->inexact (hash-ref theirs key))))
     (for ([ours (in-list (hash-ref arrays 'value))]
           [want (in-list (hash-ref theirs 'value))])
       (check-within-root ours want))
     (check-close (host-vector->list ((if classify?
                                          decision-tree-classifier-result-feature-importances
                                          decision-tree-regressor-result-feature-importances)
                                      fitted))
                  (hash-ref theirs 'feature_importances)
                  1e-12)
     (define queries (list*->host-matrix (hash-ref data 'queries)))
     (cond
       [classify?
        (check-equal? (decision-tree-classifier-predict fitted queries) (hash-ref theirs 'predict))
        (check-close (host-matrix->list* (decision-tree-classifier-predict-proba fitted queries))
                     (hash-ref theirs 'predict_proba)
                     1e-12)]
       [else
        (check-close (host-vector->list (decision-tree-regressor-predict fitted queries))
                     (hash-ref theirs 'predict)
                     1e-12)]))))

(test-twin "where splits tie, both trees fit every row and predict as well"
  (check-twin
   decision_tree.py
   (list (tree-request "alternating" "classify" "gini") (tree-request "digits" "classify" "gini"))
   (lambda (request theirs)
     (define data (rows-and-labels request))
     (match-define (hash* ['X X] ['y y] ['queries queries]) data)
     (define fitted (fit-ours request data))
     (check-equal? (decision-tree-classifier-predict fitted (list*->host-matrix X)) y)
     (check-equal? (hash-ref theirs 'train_predict) y)
     (define found (decision-tree-classifier-predict fitted (list*->host-matrix queries)))
     (cond
       [(equal? (hash-ref request 'data) "alternating")
        (check-equal? (hash-ref (classifier-arrays fitted) 'feature) (hash-ref theirs 'feature))
        (check-equal? found (hash-ref theirs 'predict))]
       [else
        (define held (hash-ref theirs 'heldout_labels))
        (define right (for/sum ([a (in-list found)] [b (in-list held)]) (if (= a b) 1 0)))
        (check-true (>= (/ right (length held)) (- (hash-ref theirs 'heldout_accuracy) 0.03)))]))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults decision_tree.py (decision-tree-classifier-params) (hasheq 'model "classify"))
  (check-defaults decision_tree.py (decision-tree-regressor-params) (hasheq 'model "regress")))

(test-twin "max-features and min-samples-leaf resolve as scikit-learn's do"
  (define asked
    (for*/list ([cols (in-list '(1 2 3 8 10 64 100))]
                [given (in-list '(sqrt log2 0.29 0.3 0.7 1.0 1 3))]
                #:unless (and (exact-integer? given) (> given cols))
                [leaf (in-list '(0.07 0.1 0.33))]
                [rows (in-list '(100 95))])
      (list cols given leaf rows)))
  (define answers
    (ask-twin decision_tree.py
              (for/list ([case (in-list asked)])
                (match-define (list cols given leaf rows) case)
                (hasheq 'ask "resolved"
                        'cols cols
                        'rows rows
                        'max_features (if (symbol? given)
                                          (symbol->string given)
                                          given)
                        'min_samples_leaf leaf))))
  (for ([case (in-list asked)]
        [theirs (in-list answers)])
    (match-define (list cols given leaf rows) case)
    (with-check-info
     (['case case])
     (check-equal? (resolve-max-features 'twin given cols) (hash-ref theirs 'max_features_))
     (check-equal? (resolve-min-samples-leaf 'twin leaf rows) (hash-ref theirs 'min_samples_leaf)))))
