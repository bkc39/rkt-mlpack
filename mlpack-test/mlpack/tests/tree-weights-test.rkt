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
         (only-in racket/list range)
         (only-in racket/match match-define)
         rackunit)

(define models
  (list
   (list decision-tree-classifier-fit
         decision-tree-classifier-predict
         decision-tree-classifier-result-tree)
   (list decision-tree-regressor-fit
         decision-tree-regressor-predict
         decision-tree-regressor-result-tree)
   (list random-forest-classifier-fit
         random-forest-classifier-predict
         random-forest-classifier-result-tree)
   (list random-forest-regressor-fit
         random-forest-regressor-predict
         random-forest-regressor-result-tree)
   (list extra-trees-classifier-fit extra-trees-classifier-predict extra-trees-classifier-result-tree)
   (list extra-trees-regressor-fit extra-trees-regressor-predict extra-trees-regressor-result-tree)))

(define least 5e-324)

;; A number of rows, and the weight of each row whose weight is not 0.
(define cases
  '((3 #hasheqv((2 . 1.0))) (200 #hasheqv((0 . 1.0)))
                            (200 #hasheqv((7 . 1.0) (50 . 2.0) (199 . 3.0)))))

(test-case "weights whose mean rounds to 0 fit the trees of their multiples"
  (for* ([model (in-list models)]
         [c (in-list cases)])
    (match-define (list fit predict tree) model)
    (match-define (list rows weights) c)
    (define X (list*->host-matrix (map list (range rows))))
    (define y
      (list->host-vector (for/list ([i (in-range rows)])
                           (modulo i 2))))
    (define (fitted unit)
      (fit X
           y
           #:sample-weight (list->host-vector (for/list ([i (in-range rows)])
                                                (* unit (hash-ref weights i 0.0))))))
    (define (scaled ws)
      (map (lambda (w) (* least w)) ws))
    (define tiny (fitted least))
    (define ones (fitted 1.0))
    (with-check-info
     (['fit (object-name fit)] ['case c])
     (check-equal? (/ (apply + (scaled (hash-values weights))) rows) 0.0)
     (check-equal? (host-vector->list (predict tiny X)) (host-vector->list (predict ones X)))
     (check-equal? (flat-tree->hash (tree tiny))
                   (hash-update (flat-tree->hash (tree ones)) 'weighted-n-node-samples scaled)))))
