#lang racket/base

;; What the manual and the guide show of hidden Markov models, and hmm-test.rkt does not.

(require (only-in datasets/core load-dataset-table)
         mlpack/core
         mlpack/mixture
         mlpack/table
         (only-in racket/list first last split-at)
         rackunit
         (only-in "private/hmms.rkt" dice log-likelihood-of parameters steps symbols)
         (only-in "private/model-probes.rkt" ->data))

(define (eruptions)
  (table->host-matrix (load-dataset-table 'faithful) #:columns '("eruptions")))

(test-case "symbols part into two states at a small tol, and not at the default"
  (define X (symbols 0 0 0 1 0 0 2 2 1 2 2 2 0 0 0 0 2 2 2 1 2 0 0 0))
  (define spoken (categorical-hmm-fit X #:n-components 2 #:n-iter 100 #:tol 1e-6))
  (check-within (sort (last (parameters spoken)) > #:key first)
                '((0.92895 0.07105 0.0) (0.0 0.18788 0.81212))
                1e-5)
  (define short (categorical-hmm-fit X #:n-components 2 #:n-iter 100))
  (check-true (categorical-hmm-result-converged short))
  (check-true (< (log-likelihood-of short) (- (log-likelihood-of spoken) 4)))
  (check-equal? (hash-ref (categorical-hmm-params #:warm-start spoken) 'n-features) 3))

(test-case "patient parameters let the fit of ten steps converge"
  (define patient (gaussian-hmm-params #:n-components 2 #:n-iter 200 #:tol 1e-6))
  (define moves (gaussian-hmm-fit steps #:params patient))
  (check-true (gaussian-hmm-result-converged moves))
  (check-equal? (map hmm-result? (list moves (dice) steps)) '(#t #t #f)))

(test-case "a long eruption follows a short one, and three are hard to tell"
  (define X (eruptions))
  (define geyser (gaussian-hmm-fit X #:n-components 2))
  (define means (map first (->data (gaussian-hmm-result-means geyser))))
  (define-values (long short)
    (if (> (first means) (last means))
        (values 0 1)
        (values 1 0)))
  (define (transition from to)
    (host-matrix-ref (gaussian-hmm-result-transmat geyser) from to))
  (check-within (sort means <) '(2.036 4.289) 1e-3)
  (check-within (list (transition short long) (transition long short)) '(0.938 0.521) 1e-3)
  (define unsure
    (for/list ([chances (in-list (->data (hmm-predict-proba geyser X)))]
               [row (in-naturals)]
               #:do [(define sure (apply max chances))]
               #:when (< sure 0.9))
      (list row (host-matrix-ref X row 0) sure)))
  (check-within unsure '((5 2.883 0.861) (23 3.067 0.889) (243 2.9 0.814)) 1e-3))

(test-case "later eruptions score best with four states"
  (define-values (early late) (split-at (->data (eruptions)) 200))
  (define scores
    (for/list ([states (in-range 1 6)])
      (define fitted (gaussian-hmm-fit (list*->host-matrix early) #:n-components states #:n-iter 200))
      (hmm-score fitted (list*->host-matrix late))))
  (check-within scores '(-108.42 -71.23 -67.03 -56.91 -74.98) 1e-2))
