#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/flat-tree resolve-max-samples)
         (only-in racket/list count)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one ask-twin check-defaults test-twin))

(define-runtime-path forest.py "python/forest.py")

(define models
  (hash "random-forest-classifier" (cons random-forest-classifier-fit
                                         random-forest-classifier-predict)
        "extra-trees-classifier" (cons extra-trees-classifier-fit extra-trees-classifier-predict)))

(define classifiers '("extra-trees-classifier" "random-forest-classifier"))

(define (mean xs)
  (/ (apply + xs) (length xs)))

;; Our accuracy for each random-state, fitted on the twin's rows.
(define (our-scores model data seeds)
  (match-define (hash* ['X X] ['y y] ['queries queries] ['truth truth])
    (ask-one forest.py (hasheq 'ask "rows_and_labels" 'data data)))
  (match-define (cons fit predict) (hash-ref models model))
  (define rows (list*->host-matrix X))
  (define asked (list*->host-matrix queries))
  (for/list ([seed (in-range seeds)])
    (/ (count equal? (predict (fit rows y #:random-state seed) asked) truth) (length truth) 1.0)))

(define (their-scores requests)
  (ask-twin forest.py
            (for/list ([request (in-list requests)])
              (match-define (list model data) request)
              (hasheq 'ask "scores" 'data data 'model model 'seeds 5))))

;; Five seeds a side differ by about 0.0022 in accuracy (sd).
(test-twin "the mean accuracy over five seeds is scikit-learn's"
  (define asked
    (for/list ([model (in-list classifiers)])
      (list model "classes4000")))
  (for ([request (in-list asked)]
        [answer (in-list (their-scores asked))])
    (match-define (list model data) request)
    (define ours (mean (our-scores model data 5)))
    (define theirs (hash-ref answer 'mean))
    (with-check-info (['model model] ['ours ours] ['theirs theirs]) (check-= ours theirs 0.012))))

(test-twin "on the digits, a forest does as well as scikit-learn's least lucky seed"
  (define asked
    (for/list ([model (in-list classifiers)])
      (list model "digits")))
  (for ([request (in-list asked)]
        [answer (in-list (their-scores asked))])
    (match-define (list model data) request)
    (match-define (list ours) (our-scores model data 1))
    (define least (hash-ref answer 'least))
    (with-check-info (['model model] ['ours ours] ['least least])
                     (check-true (>= ours (- least 0.01))))))

(test-twin "max-samples resolves as scikit-learn's does"
  (define asked
    (for*/list ([rows (in-list '(10 95 100 101))]
                [given (in-list '(0.25 0.5 0.33 1.0 1 7))]
                #:unless (and (exact-integer? given) (> given rows)))
      (list rows given)))
  (define answers
    (ask-twin forest.py
              (for/list ([case (in-list asked)])
                (match-define (list rows given) case)
                (hasheq 'ask "resolved" 'rows rows 'max_samples given))))
  (for ([case (in-list asked)]
        [theirs (in-list answers)])
    (match-define (list rows given) case)
    (check-equal? (resolve-max-samples 'twin given #t rows)
                  (inexact->exact (hash-ref theirs 'n_samples_bootstrap))
                  (format "~a" case))))

(test-twin "the defaults are scikit-learn's"
  (for ([model (in-list '("random-forest-classifier" "extra-trees-classifier"
                                                     "random-forest-regressor"
                                                     "extra-trees-regressor"))]
        [params (in-list (list (random-forest-classifier-params)
                               (extra-trees-classifier-params)
                               (random-forest-regressor-params)
                               (extra-trees-regressor-params)))])
    (check-defaults forest.py params (hasheq 'model model))))
