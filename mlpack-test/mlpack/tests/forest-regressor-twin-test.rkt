#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/tree-oracle.rkt" column-means)
         (only-in "private/twin.rkt" ask-one ask-twin largest test-twin widest-gap))

(define-runtime-path forest.py "python/forest.py")

(define (mean xs)
  (/ (apply + xs) (length xs)))

(define (r-squared found truth)
  (define centre (mean truth))
  (- 1
     (/ (for/sum ([f (in-list found)] [t (in-list truth)]) (expt (- f t) 2))
        (for/sum ([t (in-list truth)]) (expt (- t centre) 2)))))

(define seeds 3)

;; Three seeds a side differ by about 0.0008 in R² (sd); we are 0.0014 and 0.0005
;; below, and the faults we know of move a forest by 0.011 or more.
(define r-squared-band 0.004)

;; Two means of three seeds of scikit-learn's own forests differ by at most 0.0017 in a
;; column (0.0009 for extra trees); ours are measured at 0.0012 and 0.0004.
(define importance-band 0.005)

(test-twin "on Friedman's data, the mean R² and importances over three seeds are scikit-learn's"
  (match-define (hash* ['X X] ['y y] ['queries queries] ['truth truth])
    (ask-one forest.py (hasheq 'ask "rows_and_labels" 'data "friedman")))
  (define rows (list*->host-matrix X))
  (define targets (list->host-vector y #:dtype 'float64))
  (define asked (list*->host-matrix queries))
  (define models '("extra-trees-regressor" "random-forest-regressor"))
  (for ([model (in-list models)]
        [fit (in-list (list extra-trees-regressor-fit random-forest-regressor-fit))]
        [predict (in-list (list extra-trees-regressor-predict random-forest-regressor-predict))]
        [importances (in-list (list extra-trees-regressor-result-feature-importances
                                    random-forest-regressor-result-feature-importances))]
        [answer (in-list (ask-twin
                          forest.py
                          (for/list ([model (in-list models)])
                            (hasheq 'ask "scores" 'data "friedman" 'model model 'seeds seeds))))])
    (define fits
      (for/list ([seed (in-range seeds)])
        (fit rows targets #:random-state seed)))
    (define ours
      (mean (map (lambda (fitted) (r-squared (host-vector->list (predict fitted asked)) truth))
                 fits)))
    (define theirs (hash-ref answer 'mean))
    (with-check-info (['model model] ['ours ours] ['theirs theirs])
                     (check-= ours theirs r-squared-band))
    (define our-importances
      (column-means (map (lambda (fitted) (host-vector->list (importances fitted))) fits)))
    (define gap (widest-gap our-importances (hash-ref answer 'importances)))
    (with-check-info (['model model] ['gap gap])
                     (check-= gap 0.0 importance-band)
                     (check-equal? (largest 5 our-importances) '(0 1 2 3 4)))))
