#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in mlpack/tree/private/flat-tree resolve-max-samples)
         (only-in racket/list count)
         (only-in racket/match match-define match-define-values)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt"
                  ask-one
                  ask-twin
                  check-defaults
                  column-means
                  largest
                  test-twin
                  widest-gap))

(define-runtime-path forest.py "python/forest.py")

(define models
  (hash "random-forest-classifier" (list random-forest-classifier-fit
                                         random-forest-classifier-predict
                                         random-forest-classifier-result-feature-importances)
        "extra-trees-classifier" (list extra-trees-classifier-fit
                                       extra-trees-classifier-predict
                                       extra-trees-classifier-result-feature-importances)))

(define classifiers '("extra-trees-classifier" "random-forest-classifier"))

(define seeds 3)

;; Three seeds a side differ by about 0.0057 in accuracy (sd); we are 0.0007 below
;; and 0.0063 above, and the faults we know of move a forest by 0.022 or more.
(define accuracy-band 0.012)

(define (mean xs)
  (/ (apply + xs) (length xs)))

;; Two means of three seeds of scikit-learn's own forests differ by at most 0.0034 in a
;; column (0.0019 for extra trees); ours are measured at 0.0023 and 0.0029.
(define importance-band 0.01)

(define asked-rows (make-hash))

;; The accuracy and importances of each seed's fit.
(define (our-fits model data n-seeds)
  (match-define (hash* ['X X] ['y y] ['queries queries] ['truth truth])
    (hash-ref! asked-rows
               data
               (lambda () (ask-one forest.py (hasheq 'ask "rows_and_labels" 'data data)))))
  (match-define (list fit predict importances) (hash-ref models model))
  (define rows (list*->host-matrix X))
  (define asked (list*->host-matrix queries))
  (define fits
    (for/list ([seed (in-range n-seeds)])
      (fit rows y #:random-state seed)))
  (values (map (lambda (fitted) (/ (count equal? (predict fitted asked) truth) (length truth) 1.0))
               fits)
          (map (lambda (fitted) (host-vector->list (importances fitted))) fits)))

(define (their-scores requests)
  (ask-twin forest.py
            (for/list ([request (in-list requests)])
              (match-define (list model data) request)
              (hasheq 'ask "scores" 'data data 'model model 'seeds seeds))))

(test-twin "the mean accuracy and importances over three seeds are scikit-learn's"
  (define asked
    (for/list ([model (in-list classifiers)])
      (list model "classes4000")))
  (for ([request (in-list asked)]
        [answer (in-list (their-scores asked))])
    (match-define (list model data) request)
    (define-values (scores found) (our-fits model data seeds))
    (define ours (mean scores))
    (define theirs (hash-ref answer 'mean))
    (with-check-info (['model model] ['ours ours] ['theirs theirs])
                     (check-= ours theirs accuracy-band))
    (define our-importances (column-means found))
    (define their-importances (hash-ref answer 'importances))
    (define gap (widest-gap our-importances their-importances))
    (with-check-info (['model model] ['gap gap])
                     (check-true (<= gap importance-band))
                     (check-equal? (largest 12 our-importances) (largest 12 their-importances)))))

(test-twin "on the digits, a forest does as well as scikit-learn's least lucky seed"
  (define asked
    (for/list ([model (in-list classifiers)])
      (list model "digits")))
  (for ([request (in-list asked)]
        [answer (in-list (their-scores asked))])
    (match-define (list model data) request)
    (match-define-values ((list ours) _) (our-fits model data 1))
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
