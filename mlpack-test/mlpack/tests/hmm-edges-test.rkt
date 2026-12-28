#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in mlpack/model bytes->model model->bytes)
         (only-in racket/list make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/gaussian-fields.rkt" both-types column)
         (only-in "private/hmms.rkt"
                  answers
                  categorical-by-hand
                  correlated-far
                  drawn-symbols
                  fields
                  fit-like
                  gaussian-by-hand
                  log-likelihood-of
                  mixture-by-hand
                  n-iter-of
                  parameters
                  symbols)
         (only-in "private/laws.rkt" check-refusals)
         (only-in "private/twin.rkt" check-relative))

(define (check-sums rows)
  (for ([row (in-list rows)])
    (check-within (apply + row) 1.0 1e-10)))

(define (check-accepted m X [lengths #f])
  (match-define (list _ probabilities _ _ score) (answers m X lengths))
  (check-sums probabilities)
  (check-false (eqv? score +nan.0))
  (define-values (_rows _states) (hmm-sample m 10))
  (check-equal? (fields (bytes->model (model->bytes m))) (fields m))
  (define (again n-iter)
    ((fit-like m) X #:warm-start m #:lengths lengths #:n-iter n-iter))
  (check-equal? (parameters (again 0)) (parameters m))
  (for ([n-iter (in-list '(1 5))])
    (check-true (hmm-result? (again n-iter)))))

(define (check-weights m)
  (match-define (list _ _ weights _ _) (parameters m))
  (for ([row (in-list weights)])
    (check-within (apply + row) 1.0 1e-12)))

(define near '((1 2) (2 1) (0 1) (1 0) (2 2)))

(test-case "a state never entered keeps its mean and covariance, and is left for all alike"
  (for ([m (in-list
            (list (gaussian-by-hand 'diag '(1 0) '((1 0) (0.5 0.5)) '((1 1) (7 8)) '((2 3) (4 5)))
                  (gaussian-by-hand 'full
                                    '(1 0)
                                    '((1 0) (0.5 0.5))
                                    '((1 1) (7 8))
                                    '(((2 1) (1 3)) ((4 1) (1 5))))))])
    (match-define (list _ _ (list _ mean) (list _ covariance)) (parameters m))
    (define X (list*->host-matrix near))
    (define fitted (gaussian-hmm-fit X #:warm-start m #:n-iter 3))
    (match-define (list startprob transmat (list _ mean-after) (list _ covariance-after))
      (parameters fitted))
    (check-equal? (list mean-after covariance-after) (list mean covariance))
    (check-equal? (list startprob transmat) '((1.0 0.0) ((1.0 0.0) (0.5 0.5))))
    (check-accepted fitted X))
  (define X (symbols 0 1 1 0 2))
  (define start (categorical-by-hand '(1 0) '((1 0) (0.25 0.75)) '((0.5 0.25 0.25) (0 0.5 0.5))))
  (define fitted (categorical-hmm-fit X #:warm-start start #:n-iter 3))
  (match-define (list _ (list _ left) (list _ unseen)) (parameters fitted))
  (check-equal? left '(0.5 0.5))
  (check-within unseen '(1/3 1/3 1/3) 1e-15)
  (check-accepted fitted X))

(test-case "a single row fits, and its states are left for all alike"
  (define X (list*->host-matrix '((3 4))))
  (define one (gaussian-hmm-fit X))
  (check-equal? (parameters one) '((1.0) ((1.0)) ((3.0 4.0)) ((1e-6 1e-6))))
  (define two
    (gaussian-by-hand 'diag '(0.5 0.5) '((0.9 0.1) (0.1 0.9)) '((3 3) (5 5)) '((1 1) (1 1))))
  (match-define (list _ transmat _ _) (parameters (gaussian-hmm-fit X #:warm-start two)))
  (check-equal? transmat '((0.5 0.5) (0.5 0.5)))
  (match-define (list _ symbol-transmat _)
    (parameters (categorical-hmm-fit (symbols 1) #:n-components 2)))
  (check-equal? symbol-transmat '((0.5 0.5) (0.5 0.5))))

(define (scaled-score m drawn)
  (match-define (list startprob transmat emissionprob) (parameters m))
  (define emitted (list->vector (apply map list emissionprob)))
  (define arriving (apply map list transmat))
  (for/fold ([before #f]
             [total 0.0]
             #:result total)
            ([symbol (in-list drawn)])
    (define reached
      (if before
          (for/list ([chances (in-list arriving)])
            (apply + (map * before chances)))
          startprob))
    (define weighed (map * reached (vector-ref emitted symbol)))
    (define scale (apply + weighed))
    (values (map (lambda (w) (/ w scale)) weighed) (+ total (log scale)))))

(test-case "a sequence of 100,000 rows is scored without underflow"
  (define X (drawn-symbols 100000 4))
  (define m
    (categorical-by-hand '(0.5 0.5) '((0.9 0.1) (0.2 0.8)) '((0.6 0.4 0 0) (0.1 0.2 0.3 0.4))))
  (check-relative (list (hmm-score m X)) (list (scaled-score m (host-vector->list X))) 1e-10)
  (check-sums (host-matrix->list* (hmm-predict-proba m X))))

(test-case "a symbol that a fit never saw has probability 0 and makes a sequence impossible"
  (define m (categorical-hmm-fit (symbols 0 1 1 0 1) #:n-components 2 #:n-features 3))
  (match-define (list _ _ (list (list _ _ first) (list _ _ second))) (parameters m))
  (check-equal? (list first second) '(0.0 0.0))
  (define X (symbols 0 1 2 1))
  (check-equal? (hmm-score m X) -inf.0)
  (check-refusals ["hmm-predict: X: row 2 is impossible under the model" (hmm-predict m X)]))

(test-case "a state that no row can be in gives an unseen symbol, where a sequence can reach it"
  (define start
    (categorical-by-hand '(1 0 0)
                         '((0.5 0.5 0) (0 1 0) (0 0 1))
                         '((0.9 0.05 0.05) (0.05 0.9 0.05) (0.3 0.3 0.4))))
  (define (score-after-a-step X)
    (define fitted (categorical-hmm-fit X #:warm-start start #:n-iter 1 #:tol 0))
    (match-define (list _ _ (list (list _ _ first) (list _ _ second) third)) (parameters fitted))
    (check-equal? (list first second) '(0.0 0.0))
    (check-relative third '(1/3 1/3 1/3) 1e-12)
    (hmm-score fitted (symbols 0 1 2)))
  (check-relative (list (score-after-a-step (symbols 0 1))) '(-2.302585092994046) 1e-12)
  (check-equal? (score-after-a-step (symbols 0 1 1)) -inf.0))

(test-case "a row 1,000 away from every mean has a finite score, and probabilities"
  (for ([covariance-type (in-list both-types)]
        [covariances (in-list '((((1 0.5) (0.5 1)) ((2 0) (0 2))) ((1 1) (2 2))))])
    (define m
      (gaussian-by-hand covariance-type '(0.5 0.5) '((0.9 0.1) (0.2 0.8)) '((0 0) (1 1)) covariances))
    (match-define (list _ probabilities best _ score)
      (answers m (list*->host-matrix '((0 0) (1000 1000) (1 1)))))
    (check-true (and (rational? best) (rational? score)))
    (check-sums probabilities)))

(test-case "probabilities add up to 1 where the log densities are as large as 1e15"
  (define m
    (gaussian-by-hand 'diag '(0.5 0.5) '((0.7 0.3) (0.4 0.6)) '((1e6) (1e6)) '((1e-6) (1e-6))))
  (match-define (list _ probabilities _ _ _) (answers m (column 0 1 0 1 1)))
  (check-sums probabilities))

(test-case "a state whose exponent has infinite terms of both signs is one out of reach"
  (define X (list*->host-matrix near))
  (for ([startprob (in-list '((0.5 0.5) (1 0)))])
    (define (outcome r n-iter)
      (define m (correlated-far startprob #:correlation r))
      (define fitted (gaussian-hmm-fit X #:warm-start m #:n-iter n-iter #:tol 0))
      (match-define (list _ probabilities _ _ _) (answers m X))
      (check-equal? (map car probabilities) (make-list 5 1.0))
      (check-equal? (n-iter-of fitted) n-iter)
      (check-accepted fitted X)
      (match-define (list fitted-startprob transmat (list mean _) (list covariance _))
        (parameters fitted))
      (list (answers m X) fitted-startprob transmat mean covariance (log-likelihood-of fitted)))
    (for ([n-iter (in-list '(0 1 5))])
      (check-equal? (outcome 0.9 n-iter) (outcome 0 n-iter)))))

(test-case "a component whose exponent has infinite terms of both signs is one out of reach"
  (define X (list*->host-matrix near))
  (define (outcome r n-iter)
    (define m
      (mixture-by-hand 'full
                       '(1)
                       '((1))
                       '((0.5 0.5))
                       '(((1 1) (1e200 5e199)))
                       `((((9 0) (0 9)) ((1 ,r) (,r 1))))))
    (define fitted (gmm-hmm-fit X #:warm-start m #:n-iter n-iter #:tol 0))
    (check-equal? (n-iter-of fitted) n-iter)
    (check-accepted fitted X)
    (match-define (list _ _ weights (list (list mean far-mean)) (list (list covariance _)))
      (parameters fitted))
    (check-equal? far-mean '(1e200 5e199))
    (list (answers m X) weights mean covariance (log-likelihood-of fitted)))
  (for ([n-iter (in-list '(0 1 5))])
    (check-equal? (outcome 0.9 n-iter) (outcome 0 n-iter))))

(test-case "a start with every state out of reach is refused, not converged"
  (define m
    (gaussian-by-hand 'full
                      '(0.5 0.5)
                      '((0.5 0.5) (0.5 0.5))
                      '((1e200 5e199) (1e200 5e199))
                      '(((1 0.9) (0.9 1)) ((1 0) (0 1)))))
  (define X (list*->host-matrix near))
  (check-refusals ["gaussian-hmm-fit: X: row 0 is impossible under warm-start"
                   (gaussian-hmm-fit X #:warm-start m)]
                  ["hmm-predict: X: row 0 is impossible under the model" (hmm-predict m X)])
  (check-equal? (hmm-score m X) -inf.0))

(define ends-far-off (column 0 1 0 1 1 0 1 0 0 1 1e4))

(test-case "what a fit gives is a start and a model, from starts far off and after any steps"
  (for* ([covariance-type (in-list both-types)]
         [variance (in-list '(1 1e-3 1e-6))]
         [centre (in-list '(10 1e3 1e6))]
         [first-centre (in-list (list centre 0.5))]
         [X (in-list (list (column 0 1 0 1 1) ends-far-off))]
         [n-iter (in-list '(1 2 30))])
    (define spread
      (case covariance-type
        [(diag) (list variance)]
        [else (list (list variance))]))
    (define start
      (gaussian-by-hand covariance-type
                        '(0.5 0.5)
                        '((0.7 0.3) (0.4 0.6))
                        (list (list first-centre) (list centre))
                        (list spread spread)))
    (with-check-info (['start (list covariance-type variance first-centre centre n-iter)] ['X X])
                     (define fitted (gaussian-hmm-fit X #:warm-start start #:n-iter n-iter #:tol 0))
                     (check-equal? (n-iter-of fitted) n-iter)
                     (check-accepted fitted X))))

(test-case "a mixture's fit is a start and a model too, however far its start and its components"
  (for* ([covariance-type (in-list both-types)]
         [variance (in-list '(1 1e-3 1e-6))]
         [centre (in-list '(10 1e3 1e6))]
         [first-centre (in-list (list centre 0.5))]
         [X (in-list (list (column 0 1 0 1 1) ends-far-off))]
         [n-iter (in-list '(1 2 30))])
    (define spread
      (case covariance-type
        [(diag) (list variance)]
        [else (list (list variance))]))
    (define means (list (list first-centre) (list centre)))
    (define spreads (list spread spread))
    (define start
      (mixture-by-hand covariance-type
                       '(0.5 0.5)
                       '((0.7 0.3) (0.4 0.6))
                       '((0.7 0.3) (0.5 0.5))
                       (list means means)
                       (list spreads spreads)))
    (with-check-info (['start (list covariance-type variance first-centre centre n-iter)] ['X X])
                     (define fitted (gmm-hmm-fit X #:warm-start start #:n-iter n-iter #:tol 0))
                     (check-equal? (n-iter-of fitted) n-iter)
                     (check-weights fitted)
                     (check-accepted fitted X))))

(test-case "a fit at the defaults takes sequences whose last row is a state of its own"
  (for* ([covariance-type (in-list both-types)]
         [last-row (in-list '(50 1e3 1e4 1e6 1e10))]
         [lengths (in-list '(#f (5 6)))])
    (define X (column 0 1 0 1 1 0 1 0 0 1 last-row))
    (define fitted
      (gaussian-hmm-fit X #:n-components 2 #:lengths lengths #:covariance-type covariance-type))
    (match-define (list _ transmat _ _) (parameters fitted))
    (for ([row (in-list transmat)])
      (check-within (apply + row) 1.0 1e-12))
    (check-accepted fitted X lengths)))

(test-case "a diagonal state 1.4e154 away is in reach of a path's first row alone"
  (define m (gaussian-by-hand 'diag '(1) '((1)) '((0)) '((1e300))))
  (match-define (list path probabilities best _ score) (answers m (column 1e154)))
  (check-equal? (list path probabilities best) (list '(0) '((1.0)) score))
  (define first-row (column 1.4e154 1))
  (check-equal? (hmm-score m first-row) -inf.0)
  (check-equal? (host-vector->list (hmm-predict m first-row)) '(0 0))
  (define-values (first-best first-path) (hmm-decode m first-row))
  (check-equal? (host-vector->list first-path) '(0 0))
  (check-relative (list first-best) '(-9.8e7) 1e-4)
  (define second-row (column 1 1.4e154))
  (check-equal? (hmm-score m second-row) -inf.0)
  (check-refusals
   ["hmm-predict-proba: X: row 0 is impossible under the model" (hmm-predict-proba m first-row)]
   ["hmm-predict: X: row 1 is impossible under the model" (hmm-predict m second-row)]
   ["hmm-predict-proba: X: row 1 is impossible under the model" (hmm-predict-proba m second-row)]
   ["hmm-decode: X: row 1 is impossible under the model" (hmm-decode m second-row)]))

(define (few-rows size)
  (list*->host-matrix (for/list ([_ (in-range 2)])
                        (for/list ([_ (in-range 4)])
                          (* size (+ 0.5 (random)))))))

(test-case "a path scores above its sequence by rounding alone, more where a covariance is singular"
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed 1)
    (for* ([size+tolerance (in-list '((1 1e-9) (100 1e-5) (1e4 1e-2)))]
           [_ (in-range 20)])
      (match-define (list size tolerance) size+tolerance)
      (define X (few-rows size))
      (define m (gaussian-hmm-fit X #:covariance-type 'full))
      (define-values (best _path) (hmm-decode m X))
      (define score (hmm-score m X))
      (check <= best (+ score (* tolerance (abs score)))))))
