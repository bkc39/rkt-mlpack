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
         (only-in racket/list make-list range)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" cycle))

(struct model (fit predict importances tree))

(define models
  (list (model decision-tree-classifier-fit
               decision-tree-classifier-predict
               decision-tree-classifier-result-feature-importances
               decision-tree-classifier-result-tree)
        (model decision-tree-regressor-fit
               decision-tree-regressor-predict
               decision-tree-regressor-result-feature-importances
               decision-tree-regressor-result-tree)
        (model random-forest-classifier-fit
               random-forest-classifier-predict
               random-forest-classifier-result-feature-importances
               random-forest-classifier-result-tree)
        (model random-forest-regressor-fit
               random-forest-regressor-predict
               random-forest-regressor-result-feature-importances
               random-forest-regressor-result-tree)
        (model extra-trees-classifier-fit
               extra-trees-classifier-predict
               extra-trees-classifier-result-feature-importances
               extra-trees-classifier-result-tree)
        (model extra-trees-regressor-fit
               extra-trees-regressor-predict
               extra-trees-regressor-result-feature-importances
               extra-trees-regressor-result-tree)))

(define least 5e-324)

(define (scaled weights)
  (map (lambda (w) (* least w)) weights))

(define (line rows)
  (map list (range rows)))

(define two-columns (map list (range 200) (cycle 200 0 7 3 10 6 2 9 5 1 8 4)))

;; X, y, and the weight of each row whose weight is not 0.
(define cases-of-mean-0
  `((,(line 3) ,(cycle 3 0 1) #hasheqv((2 . 1.0)))
    (,(line 200) ,(cycle 200 0 1) #hasheqv((0 . 1.0)))
    (,(line 200) ,(cycle 200 0 1) #hasheqv((7 . 1.0) (50 . 2.0) (199 . 3.0)))
    (,two-columns ,(cycle 200 0 0 0 0 0 0 0 1 1 1 1 1 1)
                  ,(for/hasheqv ([row (in-range 0 200 4)])
                     (values row (+ 1.0 (modulo row 3)))))))

(define cases (cons '(((0 0) (1 0) (2 1)) (0 1 1) #hasheqv((0 . 1.0) (1 . 1.0))) cases-of-mean-0))

(test-case "the means of the weights round to 0"
  (for ([case (in-list cases-of-mean-0)])
    (match-define (list rows _ weights) case)
    (check-equal? (/ (apply + (scaled (hash-values weights))) (length rows)) 0.0)))

(test-case "weights near the least double fit the trees and importances of their multiples"
  (for* ([m (in-list models)]
         [case (in-list cases)])
    (match-define (list rows classes weights) case)
    (define X (list*->host-matrix rows))
    (define y (list->host-vector classes))
    (define (fit-weighted unit)
      ((model-fit m) X
                     y
                     #:sample-weight (list->host-vector (for/list ([i (in-range (length rows))])
                                                          (* unit (hash-ref weights i 0.0))))))
    (define tiny (fit-weighted least))
    (define ones (fit-weighted 1.0))
    (define (importances fitted)
      (host-vector->list ((model-importances m) fitted)))
    (with-check-info (['fit (object-name (model-fit m))] ['weights weights])
                     (check-equal? (host-vector->list ((model-predict m) tiny X))
                                   (host-vector->list ((model-predict m) ones X)))
                     (check-equal? (flat-tree->hash ((model-tree m) tiny))
                                   (hash-update (flat-tree->hash ((model-tree m) ones))
                                                'weighted-n-node-samples
                                                scaled))
                     (check-equal? (importances tiny) (importances ones)))))

(test-case "a power-of-two scale changes no importance where weights times impurities overflow"
  (define X (list*->host-matrix two-columns))
  (define y (list->host-vector (cycle 200 0.0 1e140 3e140 2e140 5e140 4e140 7e140)))
  (define (importances weight)
    (host-vector->list
     (decision-tree-regressor-result-feature-importances
      (decision-tree-regressor-fit X y #:sample-weight (list->host-vector (make-list 200 weight))))))
  (check-equal? (importances (expt 2.0 100)) (importances 1.0)))
