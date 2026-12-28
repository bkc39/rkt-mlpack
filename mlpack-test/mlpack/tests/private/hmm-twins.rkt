#lang racket/base

(require (only-in mlpack/core list*->host-matrix)
         (only-in racket/list append* last)
         (only-in racket/match match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "hmms.rkt" answers categorical-by-hand gaussian-by-hand mixture-by-hand symbols)
         (only-in "twin.rkt" ask-twin check-relative rows-of))

(provide (struct-out answered)
         check-answers
         hmm.py
         model-of
         request-for
         samples-of
         with-ask
         without)

(define-runtime-path hmm.py "../python/hmm.py")

(define limits '((0 1) (0 5) (0 20) (1e-2 10) (1e-2 500) (1e-6 500)))
(define categorical-limits '((0 1) (0 5) (0 20) (1e-2 10) (1e-2 500) (1e-6 900)))

(define (request-for kind data states lengths [n-features #f])
  (hasheq 'kind kind
          'data data
          'n-components states
          'lengths lengths
          'n-features (or n-features 0)
          'limits (if n-features categorical-limits limits)))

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

(define (check-answers fits)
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

(define (without params . keys)
  (for/fold ([params params]) ([key (in-list keys)])
    (hash-remove params key)))
