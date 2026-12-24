#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/list count drop last make-list take)
         (only-in racket/match match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one check-close check-defaults check-twin test-twin))

(define-runtime-path adaboost.py "python/adaboost.py")

;; Stumps pick scikit-learn's split every round, so the weights agree to 1e-12.
(define weight-band 1e-12)
(define probability-band 1e-13)

;; Deeper trees differ only where splits tie.
(define label-bands (hash "cancer" 4 "made" 2))
(define accuracy-band 0.02)

(define asked-rows (make-hash))

(define (rows-and-labels data)
  (hash-ref! asked-rows
             data
             (lambda () (ask-one adaboost.py (hasheq 'ask "rows_and_labels" 'data data)))))

(define (boost-request data criterion max-depth n-estimators)
  (hasheq 'ask "boost"
          'data data
          'criterion criterion
          'max_depth max-depth
          'n_estimators n-estimators))

(define (fit-ours request)
  (match-define (hash* ['data data] ['criterion criterion] ['max_depth depth] ['n_estimators n])
    request)
  (match-define (hash* ['X X] ['y y] ['queries queries] ['truth truth]) (rows-and-labels data))
  (define fitted
    (adaboost-classifier-fit (list*->host-matrix X)
                             y
                             #:criterion (string->symbol criterion)
                             #:max-depth depth
                             #:n-estimators n))
  (define asked (list*->host-matrix queries))
  (values (host-vector->list (adaboost-classifier-result-estimator-weights fitted))
          (host-matrix->list* (adaboost-classifier-predict-proba fitted asked))
          (adaboost-classifier-predict fitted asked)
          truth))

(define (accuracy labels truth)
  (/ (count equal? labels truth) (length truth) 1.0))

(test-twin "with stumps, the weights, probabilities and labels are scikit-learn's"
  (check-twin adaboost.py
              (for*/list ([data (in-list '("cancer" "made"))]
                          [criterion (in-list '("gini" "entropy"))]
                          [n (in-list '(50 200))])
                (boost-request data criterion 1 n))
              (lambda (request theirs)
                (define-values (weights probabilities labels _) (fit-ours request))
                (match-define (hash* ['weights their-weights] ['unused_weights unused]) theirs)
                (check-equal? (length weights) (length their-weights))
                (check-equal? unused (make-list (length unused) 0.0))
                (check-close weights their-weights weight-band)
                (check-close probabilities (hash-ref theirs 'predict_proba) probability-band)
                (check-equal? labels (hash-ref theirs 'predict)))))

(test-twin "with trees of depth 3, they differ only where splits tie"
  (check-twin adaboost.py
              (for*/list ([data (in-list '("cancer" "made"))]
                          [criterion (in-list '("gini" "entropy"))])
                (boost-request data criterion 3 50))
              (lambda (request theirs)
                (define-values (weights _ labels truth) (fit-ours request))
                (define their-labels (hash-ref theirs 'predict))
                (check-equal? (length weights) (length (hash-ref theirs 'weights)))
                (check-pred (lambda (differing)
                              (<= differing (hash-ref label-bands (hash-ref request 'data))))
                            (count (lambda (a b) (not (equal? a b))) labels their-labels))
                (check-within (accuracy labels truth) (accuracy their-labels truth) accuracy-band))))

(test-twin "the six rows are worked by hand by scikit-learn too"
  (check-twin adaboost.py
              (list (boost-request "six" "gini" 1 2))
              (lambda (request theirs)
                (define-values (weights probabilities labels _) (fit-ours request))
                (check-close weights (hash-ref theirs 'weights) 1e-15)
                (check-close probabilities (hash-ref theirs 'predict_proba) 1e-15)
                (check-equal? labels (hash-ref theirs 'predict)))))

(test-twin "after other trees, a tree right on every row weighs 2 where scikit-learn's weighs 1"
  (check-twin adaboost.py
              (list (boost-request "perfect-fourth" "gini" 2 10)
                    (boost-request "perfect-third" "gini" 2 10))
              (lambda (request theirs)
                (define-values (weights _ labels truth) (fit-ours request))
                (match-define (hash* ['weights their-weights] ['predict their-labels]) theirs)
                (match (hash-ref request 'data)
                  ["perfect-fourth"
                   (check-equal? (length their-weights) 4)
                   (check-equal? (last their-weights) 1.0)
                   (check >= (length weights) 4)
                   (check-close (take weights 3) (take their-weights 3) weight-band)
                   (for ([w (in-list (drop weights 3))])
                     (check >= w 2.0))
                   (check-equal? labels truth)
                   (check-equal? (count (lambda (a b) (not (equal? a b))) labels their-labels) 1)]
                  ["perfect-third"
                   (check-equal? (length their-weights) 3)
                   (check-equal? (last their-weights) 1.0)
                   (check >= (length weights) 3)
                   (check-close (take weights 2) (take their-weights 2) weight-band)
                   (for ([w (in-list (drop weights 2))])
                     (check >= w 2.0))]))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults adaboost.py (adaboost-classifier-params)))
