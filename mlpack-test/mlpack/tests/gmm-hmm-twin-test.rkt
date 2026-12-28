#lang racket/base

(require mlpack/mixture
         (only-in racket/match match match-define)
         (only-in racket/promise delay force)
         rackunit
         (only-in "private/hmm-twins.rkt"
                  answered
                  answered-request
                  check-answers
                  hmm.py
                  model-of
                  request-for
                  samples-of
                  with-ask
                  without)
         (only-in "private/hmms.rkt" continued parameters)
         (only-in "private/twin.rkt" ask-twin check-defaults check-near-largest test-twin))

(define mixture-steps '(1 5 20))
(define mixture-cases '(("iris" 3 (50 60 40)) ("wine" 3 (178)) ("short-sequences" 3 (300 1 2 597))))

;; After 7, 1 and 19 steps hmmlearn's three full components have too few rows for it.
(define steps-of-three-full (hash "iris" '(1 5) "wine" '(1) "short-sequences" '(1 5)))

(define (mixture-requests)
  (for*/list ([kind (in-list '("full" "diag"))]
              [data+chain (in-list mixture-cases)]
              [n-mix (in-list '(1 2 3))])
    (match-define (cons data _) data+chain)
    (hash-set* (apply request-for kind data+chain)
               'n-mix
               n-mix
               'steps
               (if (and (equal? kind "full") (= n-mix 3))
                   (hash-ref steps-of-three-full data)
                   mixture-steps))))

(define mixture-fits
  (delay
    (define asked
      (for/list ([request (in-list (mixture-requests))])
        (hash-set request 'ask "started")))
    (define starts (ask-twin hmm.py asked))
    (define all-theirs (ask-twin hmm.py (with-ask "stepped" asked 'start starts)))
    (for/list ([request (in-list asked)]
               [start (in-list starts)]
               [theirs (in-list all-theirs)])
      (match-define (hash* ['kind kind] ['data data] ['lengths lengths]) request)
      (define X (samples-of kind data))
      (define ours (model-of kind start))
      (define fits
        (for/list ([n-iter (in-list (hash-ref request 'steps))])
          (continued ours X lengths n-iter)))
      (answered request X ours fits theirs))))

(test-twin "a mixture's parameters are hmmlearn's, once its covariances are about the new means"
  (for ([answer (in-list (force mixture-fits))])
    (match-define (answered request _ _ fits all-theirs) answer)
    (for ([n-iter (in-list (hash-ref request 'steps))]
          [fitted (in-list fits)]
          [theirs (in-list all-theirs)])
      (with-check-info (['request request] ['n-iter n-iter])
                       (for ([got (in-list (parameters fitted))]
                             [key (in-list '(startprob transmat weights means covariances))])
                         (check-near-largest got (hash-ref theirs key) 1e-10))))))

(test-twin "scores, probabilities and paths of mixtures are hmmlearn's under the model it fitted"
  (define (accepted? answer)
    (match (answered-request answer)
      [(hash* ['kind "full"] ['data "wine"] ['n-mix 3]) #f]
      [_ #t]))
  (check-answers (filter accepted? (force mixture-fits))))

(test-twin "the defaults of mixtures are hmmlearn's"
  (check-defaults hmm.py (without (gmm-hmm-params) 'warm-start 'reg-covar) (hasheq 'kind "mixture")))
