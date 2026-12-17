#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one ask-twin test-twin))

(define-runtime-path forest.py "python/forest.py")

(define (mean xs)
  (/ (apply + xs) (length xs)))

(define (r-squared found truth)
  (define centre (mean truth))
  (- 1
     (/ (for/sum ([f (in-list found)] [t (in-list truth)]) (expt (- f t) 2))
        (for/sum ([t (in-list truth)]) (expt (- t centre) 2)))))

;; Five seeds a side differ by about 0.0007 in R² (sd).
(test-twin "on Friedman's data, the mean R² over five seeds is scikit-learn's"
  (match-define (hash* ['X X] ['y y] ['queries queries] ['truth truth])
    (ask-one forest.py (hasheq 'ask "rows_and_labels" 'data "friedman")))
  (define rows (list*->host-matrix X))
  (define targets (list->host-vector y #:dtype 'float64))
  (define asked (list*->host-matrix queries))
  (define models '("extra-trees-regressor" "random-forest-regressor"))
  (for ([model (in-list models)]
        [fit (in-list (list extra-trees-regressor-fit random-forest-regressor-fit))]
        [predict (in-list (list extra-trees-regressor-predict random-forest-regressor-predict))]
        [answer (in-list (ask-twin
                          forest.py
                          (for/list ([model (in-list models)])
                            (hasheq 'ask "scores" 'data "friedman" 'model model 'seeds 5))))])
    (define ours
      (mean (for/list ([seed (in-range 5)])
              (r-squared (host-vector->list (predict (fit rows targets #:random-state seed) asked))
                         truth))))
    (define theirs (hash-ref answer 'mean))
    (with-check-info (['model model] ['ours ours] ['theirs theirs]) (check-= ours theirs 0.006))))
