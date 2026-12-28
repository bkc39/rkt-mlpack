#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in racket/list append* last)
         (only-in racket/match match match-define)
         (only-in racket/promise delay force)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/hmms.rkt"
                  answers
                  categorical-by-hand
                  check-converged-as
                  continued
                  gaussian-by-hand
                  mixture-by-hand
                  parameters
                  symbols)
         (only-in "private/twin.rkt"
                  ask-twin
                  check-defaults
                  check-near-largest
                  check-relative
                  rows-of
                  test-twin))

(define-runtime-path hmm.py "python/hmm.py")

(define limits '((0 1) (0 5) (0 20) (1e-2 10) (1e-2 500) (1e-6 500)))
(define categorical-limits '((0 1) (0 5) (0 20) (1e-2 10) (1e-2 500) (1e-6 900)))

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

(define (request-for kind data states lengths [n-features #f])
  (hasheq 'kind kind
          'data data
          'n-components states
          'lengths lengths
          'n-features (or n-features 0)
          'limits (if n-features categorical-limits limits)))

(define (requests)
  (append (for*/list ([kind (in-list '("full" "diag"))]
                      [data+chain (in-list gaussian-cases)])
            (apply request-for kind data+chain))
          (for/list ([data+chain (in-list categorical-cases)])
            (apply request-for "categorical" data+chain))))

(define (model-of kind theirs)
  (match-define (hash* ['startprob startprob] ['transmat transmat]) theirs)
  (match theirs
    [(hash* ['emissionprob emissionprob]) (categorical-by-hand startprob transmat emissionprob)]
    [(hash* ['weights weights] ['means means] ['covariances covariances])
     (mixture-by-hand (string->symbol kind) startprob transmat weights means covariances)]
    [(hash* ['means means] ['covariances covariances])
     (gaussian-by-hand (string->symbol kind) startprob transmat means covariances)]))

(define (samples-of kind data)
  (define rows (rows-of hmm.py data))
  (if (equal? kind "categorical")
      (apply symbols (append* rows))
      (list*->host-matrix rows)))

(define (with-ask ask asked key values)
  (for/list ([request (in-list asked)]
             [value (in-list values)])
    (hash-set* request 'ask ask key value)))

(struct answered (request X start fits theirs))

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
  (define (accepted? answer)
    (match (answered-request answer)
      [(hash* ['kind "full"] ['data "wine"] ['n-mix 3]) #f]
      [_ #t]))
  (define fits (append (force all-fits) (filter accepted? (force mixture-fits))))
  (define models
    (for/list ([answer (in-list fits)])
      (last (answered-theirs answer))))
  (define asked (with-ask "assessed" (map answered-request fits) 'model models))
  (for ([answer (in-list fits)]
        [request (in-list asked)]
        [model (in-list models)]
        [theirs (in-list (ask-twin hmm.py asked))])
    (match-define (hash* ['kind kind] ['data data] ['lengths lengths]) request)
    (match-define (hash* ['score score]
                         ['probabilities probabilities]
                         ['log-probability log-probability]
                         ['path path])
      theirs)
    (match-define (list our-path ours best _ our-score)
      (answers (model-of kind model) (answered-X answer) lengths))
    (with-check-info
     (['data data] ['kind kind])
     (check-relative (list our-score best) (list score log-probability) 1e-12)
     (check-within ours probabilities 1e-10)
     ;; Paths of symbols are often equally likely, and then the libraries choose differently.
     (unless (equal? kind "categorical")
       (check-equal? our-path path)))))

(test-twin "the defaults are hmmlearn's"
  (define (without params . keys)
    (for/fold ([params params]) ([key (in-list keys)])
      (hash-remove params key)))
  (check-defaults hmm.py
                  (without (gaussian-hmm-params) 'warm-start 'reg-covar)
                  (hasheq 'kind "gaussian"))
  (check-defaults hmm.py (without (gmm-hmm-params) 'warm-start 'reg-covar) (hasheq 'kind "mixture"))
  (check-defaults hmm.py
                  (without (categorical-hmm-params) 'warm-start 'n-features)
                  (hasheq 'kind "categorical")))
