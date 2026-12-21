#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/list count make-list)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one check-close check-defaults check-twin test-twin))

(define-runtime-path adaboost.py "python/adaboost.py")

;; With stumps every round picks scikit-learn's split: over 200 rounds the weights
;; differ by at most 1.3e-13 of themselves (7.7e-14 as check-close measures) and the
;; probabilities by 8.7e-15.
(define weight-band 1e-12)
(define probability-band 1e-13)

;; With trees of depth 3, splits that tie send held-out rows elsewhere: at random
;; states 0 to 2, at most 2 of 143 labels differ on cancer and 0 of 500 on made, and
;; accuracy by 0.007.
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
                (match-define (hash* ['weights their-weights] ['padding padding]) theirs)
                (check-equal? (length weights) (length their-weights))
                (check-equal? padding (make-list (length padding) 0.0))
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

(test-twin "the defaults are scikit-learn's"
  (check-defaults adaboost.py (adaboost-classifier-params)))
