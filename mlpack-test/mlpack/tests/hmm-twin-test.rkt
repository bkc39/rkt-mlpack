#lang racket/base

(require mlpack/mixture
         (only-in racket/match match-define)
         (only-in racket/promise delay force)
         rackunit
         (only-in "private/hmm-twins.rkt"
                  answered
                  check-answers
                  hmm.py
                  model-of
                  request-for
                  samples-of
                  with-ask
                  without)
         (only-in "private/hmms.rkt" check-converged-as continued parameters)
         (only-in "private/twin.rkt" ask-twin check-defaults check-near-largest test-twin))

;; Data, states and the sequences' lengths; for symbols also how many there are.
(define gaussian-cases
  '(("iris" 3 (50 60 40)) ("wine" 3 (178))
                          ("short-sequences" 3 (300 1 2 597))
                          ("five-states" 5 (1000 1000 1000))))
(define categorical-cases
  `(("four-symbols" 2 (200) 4) ("six-symbols" 3 (1 999 2000) 6)
                               ("thirty-symbols" 6
                                                 ,(for/list ([_ (in-range 10)])
                                                    500)
                                                 30)))

(define (requests)
  (append (for*/list ([kind (in-list '("full" "diag"))]
                      [data+chain (in-list gaussian-cases)])
            (apply request-for kind data+chain))
          (for/list ([data+chain (in-list categorical-cases)])
            (apply request-for "categorical" data+chain))))

(define all-fits
  (delay
    (define asked
      (for/list ([request (in-list (requests))])
        (hash-set request 'ask "started")))
    (define starts (ask-twin hmm.py asked))
    (define all-theirs (ask-twin hmm.py (with-ask "fitted" asked 'start starts)))
    (for/list ([request (in-list asked)]
               [start (in-list starts)]
               [theirs (in-list all-theirs)])
      (match-define (hash* ['kind kind] ['data data] ['lengths lengths] ['limits limits]) request)
      (define X (samples-of kind data))
      (define ours (model-of kind start))
      (define fits
        (for/list ([limit (in-list limits)])
          (match-define (list tol n-iter) limit)
          (continued ours X lengths n-iter #:tol tol)))
      (answered request X ours fits theirs))))

(define (check-fits check)
  (for ([answer (in-list (force all-fits))])
    (match-define (answered request _ _ fits all-theirs) answer)
    (for ([limit (in-list (hash-ref request 'limits))]
          [fitted (in-list fits)]
          [theirs (in-list all-theirs)])
      (with-check-info (['request request] ['limit limit])
                       (check (hash-ref request 'kind) limit fitted theirs)))))

(test-twin "every parameter is hmmlearn's from the same start"
  (check-fits (lambda (kind _limit fitted theirs)
                (define-values (keys tolerance)
                  (if (equal? kind "categorical")
                      (values '(startprob transmat emissionprob) 1e-9)
                      (values '(startprob transmat means covariances) 1e-10)))
                (for ([got (in-list (parameters fitted))]
                      [key (in-list keys)])
                  (check-near-largest got (hash-ref theirs key) tolerance)))))

(test-twin "a fit takes hmmlearn's number of steps, and converges where tol stops hmmlearn"
  (check-fits (lambda (_kind limit fitted theirs)
                (match-define (list tol _) limit)
                (match-define (hash* ['n-iter n-iter] ['converged converged]) theirs)
                (unless (zero? tol)
                  (check-converged-as fitted converged n-iter)))))

(test-twin "scores, probabilities and paths are hmmlearn's under the model it fitted"
  (check-answers (force all-fits)))

(test-twin "the defaults are hmmlearn's"
  (check-defaults hmm.py
                  (without (gaussian-hmm-params) 'warm-start 'reg-covar)
                  (hasheq 'kind "gaussian"))
  (check-defaults hmm.py
                  (without (categorical-hmm-params) 'warm-start 'n-features)
                  (hasheq 'kind "categorical")))
