#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in racket/flonum flexp fllog)
         (only-in racket/list argmax first index-of make-list range remove-duplicates second)
         (only-in racket/match match-define match-lambda)
         (only-in racket/math nan? pi sqr)
         rackunit
         (only-in "private/laws.rkt" mean noise)
         (only-in "private/mixtures.rkt"
                  both-types
                  by-hand
                  column
                  fields
                  parameters
                  predictions
                  two-groups
                  unit-spreads
                  with-correlated)
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/twin.rkt" check-near-largest))

(define (diagonal-of covariance)
  (for/list ([row (in-list covariance)]
             [i (in-naturals)])
    (list-ref row i)))

(define (variances-of m)
  (match-define (list _ _ covariances) (parameters m))
  (if (host-matrix? (gaussian-mixture-result-covariances m))
      covariances
      (map diagonal-of covariances)))

(test-case "two groups on a line are found with their shares, means and variances"
  (for ([covariance-type (in-list both-types)])
    (define fitted
      (gaussian-mixture-fit two-groups #:n-components 2 #:covariance-type covariance-type))
    (match-define (list weights means _ converged n-iter lower-bound) (fields fitted))
    (match-define (list (list first-mean) _) means)
    (define order (if (< first-mean 6) values reverse))
    (check-within weights '(0.5 0.5) 1e-9)
    (check-within (order means) '((1.0) (11.0)) 1e-9)
    (check-within (variances-of fitted) (make-list 2 (list (+ 2/3 1e-6))) 1e-9)
    (check-equal? (list converged n-iter) '(#t 2))
    (check-within lower-bound -1.90935315971 1e-9)
    (define labels (->data (gaussian-mixture-predict fitted two-groups)))
    (check-equal? (order (remove-duplicates labels)) '(0 1))))

(define (covariance-of rows)
  (define columns (apply map list rows))
  (define centred
    (for/list ([xs (in-list columns)])
      (define middle (mean xs))
      (for/list ([x (in-list xs)])
        (- x middle))))
  (for/list ([xs (in-list centred)])
    (for/list ([ys (in-list centred)])
      (mean (map * xs ys)))))

(test-case "one component has the columns' means and their covariance, divided by the number of rows"
  (define X (noise 40 3))
  (define rows (host-matrix->list* X))
  (define covariance
    (for/list ([row (in-list (covariance-of rows))]
               [i (in-naturals)])
      (for/list ([v (in-list row)]
                 [j (in-naturals)])
        (if (= i j)
            (+ v 1e-6)
            v))))
  (for ([covariance-type (in-list both-types)]
        [want (in-list (list covariance (diagonal-of covariance)))])
    (define fitted (gaussian-mixture-fit X #:covariance-type covariance-type))
    (match-define (list weights means covariances) (parameters fitted))
    (check-equal? weights '(1.0))
    (check-near-largest means (list (map mean (apply map list rows))) 1e-12)
    (check-near-largest covariances (list want) 1e-12)
    (check-equal? (->data (gaussian-mixture-predict-proba fitted X)) (make-list 40 '(1.0)))))

(define weights '(0.2 0.5 0.3))
(define means '((0 0) (3 -1) (-2 4)))
(define full-covariances '(((2 1/2) (1/2 1)) ((1 -3/4) (-3/4 3)) ((1/2 1/4) (1/4 4))))
(define variances (map diagonal-of full-covariances))

(define (log-density x centre covariance)
  (match-define (list (list a b) (list _ c)) covariance)
  (match-define (list dx dy) (map - x centre))
  (define determinant (- (* a c) (sqr b)))
  (define distance (/ (+ (* c (sqr dx)) (* -2 b dx dy) (* a (sqr dy))) determinant))
  (* -0.5 (+ distance (log determinant) (* 2 (log (* 2 pi))))))

(test-case "densities and probabilities are those of the formula"
  (define X (noise 30 2))
  (for ([covariance-type (in-list both-types)]
        [given (in-list (list full-covariances variances))])
    (define mixture (by-hand covariance-type weights means given))
    (define matrices
      (case covariance-type
        [(diag)
         (map (match-lambda
                [(list a c) (list (list a 0) (list 0 c))])
              given)]
        [else given]))
    (define shares
      (for/list ([x (in-list (host-matrix->list* X))])
        (for/list ([w (in-list weights)]
                   [centre (in-list means)]
                   [covariance (in-list matrices)])
          (* w (flexp (log-density x centre covariance))))))
    (match-define (list _ probabilities log-densities) (predictions mixture X))
    (check-within log-densities
                  (for/list ([row (in-list shares)])
                    (fllog (apply + row)))
                  1e-9)
    (check-within probabilities
                  (for/list ([row (in-list shares)])
                    (map (lambda (share) (/ share (apply + row))) row))
                  1e-9)))

(test-case "a row's probabilities add up to 1, and its label is where the largest is"
  (define X (noise 300 2 #:seed 2))
  (for ([covariance-type (in-list both-types)])
    (define fitted (gaussian-mixture-fit X #:n-components 4 #:covariance-type covariance-type))
    (match-define (list labels probabilities _) (predictions fitted X))
    (for ([label (in-list labels)]
          [row (in-list probabilities)])
      (check-true (andmap (lambda (p) (<= 0.0 p 1.0)) row))
      (check-within (apply + row) 1.0 1e-12)
      (check-equal? label (index-of row (apply max row))))))

(test-case "a far row's probabilities add up to 1, and equal components share it equally"
  (for* ([mean (in-list '(1e5 1e6 1e8))]
         [variance (in-list '(1 1e-6))]
         [(covariance-type spread) (in-parallel both-types (list `((,variance)) (list variance)))])
    (define (chances weights)
      (define mixture (by-hand covariance-type weights `((,mean) (,mean)) (list spread spread)))
      (->data (gaussian-mixture-predict-proba mixture two-groups)))
    (check-equal? (chances '(1/2 1/2)) (make-list 6 '(0.5 0.5)))
    (for ([row (in-list (chances '(1/4 3/4)))])
      (check-within (apply + row) 1.0 1e-12))))

(test-case "of equal components the first is a row's label"
  (for ([mixture
         (in-list (list (by-hand 'full '(1/2 1/2) '((0 0) (0 0)) '(((1 0) (0 1)) ((1 0) (0 1))))
                        (by-hand 'diag '(1/2 1/2) '((0 0) (0 0)) '((1 1) (1 1)))))])
    (check-equal? (->data (gaussian-mixture-predict mixture (noise 20 2))) (make-list 20 0))))

(test-case "a row whose densities underflow is of the nearer component"
  (define mixture (by-hand 'diag '(1/2 1/2) '((0) (1000)) '((1) (1))))
  (check-equal? (->data (gaussian-mixture-predict mixture (column 100 900))) '(0 1)))

(test-case "more components than different rows fit"
  (define X (column 0 0 0 5))
  (for ([covariance-type (in-list both-types)])
    (define fitted (gaussian-mixture-fit X #:n-components 3 #:covariance-type covariance-type))
    (match-define (list _ probabilities log-densities) (predictions fitted X))
    (check-true (for/and ([row (in-list (->data (gaussian-mixture-result-means fitted)))])
                  (and (member row '((0.0) (5.0))) #t)))
    (check > (first log-densities) (list-ref log-densities 3))
    (check-false (ormap nan? (apply append probabilities)))))

(test-case "a component that reaches no row gets weight 0, and its fit predicts and continues"
  (for ([covariance-type (in-list both-types)]
        [variances (in-list unit-spreads)])
    (define far (by-hand covariance-type '(1/2 1/2) '((6) (10000)) variances))
    (define fitted (gaussian-mixture-fit two-groups #:warm-start far))
    (match-define (list weights (list (list near) _) _ converged _ _) (fields fitted))
    (check-equal? weights '(1.0 0.0))
    (check-within near 6.0 1e-9)
    (check-true converged)
    (match-define (list labels probabilities _) (predictions fitted two-groups))
    (check-equal? labels (make-list 6 0))
    (check-equal? probabilities (make-list 6 '(1.0 0.0)))
    (define continued (gaussian-mixture-fit two-groups #:warm-start fitted))
    (check-equal? (->data (gaussian-mixture-result-weights continued)) '(1.0 0.0))))

(test-case "a correlated component out of every row's reach has no effect on others, and gets weight 0"
  (define X (list*->host-matrix '((0 0) (1 2) (2 1) (3 3) (4 1) (1 5))))
  (define (start weights)
    (with-correlated weights '((1 1) (1e200 5e199)) '(9 1) 0.9))
  (match-define (list labels probabilities log-densities) (predictions (start '(1/2 1/2)) X))
  (check-equal? labels (make-list 6 0))
  (check-equal? probabilities (make-list 6 '(1.0 0.0)))
  (define scikit-learns '(-4.83935994 -4.78380438 -4.78380438 -5.17269327 -5.22824882 -5.61713771))
  (check-within log-densities scikit-learns 1e-8)
  (for ([weights (in-list '((1/2 1/2) (1 0)))])
    (define fitted (gaussian-mixture-fit X #:warm-start (start weights)))
    (match-define (list weights-found (list near far) _ converged n-iter _) (fields fitted))
    (check-equal? weights-found '(1.0 0.0))
    (check-within near '(11/6 2) 1e-9)
    (check-equal? far '(1e200 5e199))
    (check-equal? (list converged n-iter) '(#t 3))))

(test-case "a component that reaches no row does not change the count of steps"
  (define (steps start)
    (define fitted (gaussian-mixture-fit two-groups #:warm-start start #:max-iter 5 #:tol 0))
    (list (gaussian-mixture-result-n-iter fitted) (gaussian-mixture-result-converged fitted)))
  (for ([covariance-type (in-list both-types)]
        [spread (in-list '(((90)) (90)))])
    (define near (by-hand covariance-type '(1/2 1/2) '((4) (7)) (list spread spread)))
    (define far
      (by-hand covariance-type '(1/4 1/4 1/2) '((4) (7) (1e200)) (list spread spread spread)))
    (check-equal? (steps near) '(5 #f))
    (check-equal? (steps far) '(5 #f))))

(test-case "a component that reaches no row keeps its weight where a fit may take no step"
  (for ([covariance-type (in-list both-types)]
        [spread (in-list unit-spreads)])
    (define start (by-hand covariance-type '(1/4 3/4) '((1e200) (5)) spread))
    (check-equal? (parameters (gaussian-mixture-fit two-groups #:warm-start start #:max-iter 0))
                  (parameters start))))

(test-case "the largest tolerance stops a fit after two steps"
  (for ([covariance-type (in-list both-types)])
    (define fitted
      (gaussian-mixture-fit two-groups
                            #:n-components 2
                            #:covariance-type covariance-type
                            #:tol 1e308))
    (check-equal? (gaussian-mixture-result-n-iter fitted) 2)
    (check-true (gaussian-mixture-result-converged fitted))))

(test-case "with a tolerance of 0 a fit converges once a step changes nothing"
  (for ([covariance-type (in-list both-types)])
    (define fitted
      (gaussian-mixture-fit two-groups #:n-components 2 #:covariance-type covariance-type #:tol 0))
    (check-true (gaussian-mixture-result-converged fitted))
    (check < (gaussian-mixture-result-n-iter fitted) 10)))

(test-case "a row out of every component's reach has the log density -inf.0, and no effect on others"
  (for ([mixture (in-list (list (by-hand 'full '(1) '((0 0)) '(((2 1) (1 2))))
                                (by-hand 'diag '(1) '((0 0)) '((2 2)))))])
    (define (score rows)
      (->data (gaussian-mixture-score-samples mixture (list*->host-matrix rows))))
    (check-equal? (score '((1e200 1e200) (1 2))) (cons -inf.0 (score '((1 2)))))))

(test-case "a row that a correlated component cannot reach has the density of the others"
  (define mixture (with-correlated '(1/2 1/2) '((0 0) (0 0)) '(1e200 1) 0.9))
  (define X (list*->host-matrix '((1e160 5e159) (1 1))))
  (match-define (list labels _ (list far near)) (predictions mixture X))
  (check-equal? labels '(0 1))
  (check-within (/ far -6.25e119) 1.0 1e-12)
  (check-within near -2.22697443 1e-8))

(define (sampled mixture n seed)
  (define-values (rows components) (gaussian-mixture-sample mixture n #:random-state seed))
  (list (->data rows) (->data components)))

(test-case "a seed draws the same samples again, and another seed others"
  (for ([mixture (in-list (list (by-hand 'full weights means full-covariances)
                                (by-hand 'diag weights means variances)))])
    (check-equal? (sampled mixture 50 0) (sampled mixture 50 0))
    (check-not-equal? (sampled mixture 50 0) (sampled mixture 50 1))
    (define-values (rows components) (gaussian-mixture-sample mixture))
    (check-equal? (list (->data rows) (->data components)) (sampled mixture 1 0))))

(define (check-standard-error got want deviation count)
  (check-within got want (* 5 (/ deviation (sqrt count)))))

(test-case "samples have the mixture's shares, means and covariances"
  (define draws 100000)
  (define shares '(0.3 0.7))
  (define centres '((0 0) (5 1)))
  (define spreads '(((4 3) (3 9)) ((1 -1/2) (-1/2 2))))
  (for ([mixture (in-list (list (by-hand 'full shares centres spreads)
                                (by-hand 'diag shares centres (map diagonal-of spreads))))]
        [correlated? (in-list '(#t #f))])
    (match-define (list rows components) (sampled mixture draws 0))
    (for ([share (in-list shares)]
          [centre (in-list centres)]
          [spread (in-list spreads)]
          [component (in-naturals)])
      (define drawn
        (for/list ([row (in-list rows)]
                   [c (in-list components)]
                   #:when (= c component))
          row))
      (define count (length drawn))
      (check-standard-error (/ count draws) share (sqrt (* share (- 1 share))) draws)
      (define got (covariance-of drawn))
      (for ([variance (in-list (diagonal-of spread))]
            [drawn-variance (in-list (diagonal-of got))]
            [middle (in-list centre)]
            [xs (in-list (apply map list drawn))])
        (check-standard-error (mean xs) middle (sqrt variance) count)
        (check-standard-error drawn-variance variance (* (sqrt 2) variance) count))
      (match-define (list (list a b) (list _ c)) spread)
      (define covariance (if correlated? b 0))
      (check-standard-error (second (first got))
                            covariance
                            (sqrt (+ (* a c) (sqr covariance)))
                            count))))

(test-case "a component of weight 0 is never drawn"
  (for ([shares (in-list '((0 1) (1 0) (0.3 0.1 0.6 0) (3/7 2/7 2/7 0)))])
    (define k (length shares))
    (define mixture (by-hand 'diag shares (map list (range k)) (make-list k '(1))))
    (match-define (list _ components) (sampled mixture 10000 0))
    (check-true (for/and ([c (in-list components)])
                  (positive? (list-ref shares c))))))
