#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in mlpack/model bytes->model model->bytes)
         (only-in racket/list make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/hmms.rkt"
                  answers
                  both-types
                  categorical-by-hand
                  column
                  correlated-far
                  drawn-symbols
                  fields
                  fit-like
                  gaussian-by-hand
                  log-likelihood-of
                  n-iter-of
                  parameters
                  symbols)
         (only-in "private/laws.rkt" check-refusals)
         (only-in "private/twin.rkt" check-relative))

(define (check-sums rows)
  (for ([row (in-list rows)])
    (check-within (apply + row) 1.0 1e-10)))

;; A fit's result is a model for everything that takes one.
(define (check-accepted m X)
  (match-define (list _ probabilities _ _ score) (answers m X))
  (check-sums probabilities)
  (check-false (eqv? score +nan.0))
  (define-values (_rows _states) (hmm-sample m 10))
  (check-equal? (fields (bytes->model (model->bytes m))) (fields m))
  (for ([n-iter (in-list '(0 1 5))])
    (check-equal? (parameters ((fit-like m) X #:warm-start m #:n-iter 0)) (parameters m))
    (check-true (hmm-result? ((fit-like m) X #:warm-start m #:n-iter n-iter)))))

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

;; The logarithm of the probability of drawn, by a forward pass that divides each row's
;; probabilities by their sum.
(define (scaled-score m drawn)
  (match-define (list startprob transmat emissionprob) (parameters m))
  (define emitted (apply map list emissionprob))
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
    (define weighed (map * reached (list-ref emitted symbol)))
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

(test-case "a row 1,000 away from every mean has a finite score, and probabilities"
  (for ([covariance-type (in-list both-types)]
        [covariances (in-list '(((1 1) (2 2)) (((1 0.5) (0.5 1)) ((2 0) (0 2)))))])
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

(test-case "what a fit gives is a start and a model, from starts far off and after any steps"
  (define X (column 0 1 0 1 1))
  (for* ([covariance-type (in-list both-types)]
         [variance (in-list '(1 1e-3 1e-6))]
         [centre (in-list '(10 1e3 1e6))]
         [n-iter (in-list '(1 2 30))])
    (define spread
      (case covariance-type
        [(diag) (list variance)]
        [else (list (list variance))]))
    (define start
      (gaussian-by-hand covariance-type
                        '(0.5 0.5)
                        '((0.7 0.3) (0.4 0.6))
                        (list (list centre) (list centre))
                        (list spread spread)))
    (with-check-info (['start (list covariance-type variance centre n-iter)])
                     (define fitted (gaussian-hmm-fit X #:warm-start start #:n-iter n-iter #:tol 0))
                     (check-equal? (n-iter-of fitted) n-iter)
                     (check-accepted fitted X))))
