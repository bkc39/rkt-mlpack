#lang racket/base

(require (only-in datasets/core dataset-table-names load-dataset-table)
         (only-in mlpack/core list*->host-matrix list->host-vector)
         (only-in mlpack/core/private/array blank-vector)
         (only-in mlpack/mixture
                  categorical-hmm-fit
                  categorical-hmm-result
                  categorical-hmm-result?
                  gaussian-hmm-fit
                  gaussian-hmm-result
                  gaussian-hmm-result?
                  gmm-hmm-fit
                  gmm-hmm-result
                  gmm-hmm-result?
                  hmm-decode
                  hmm-predict
                  hmm-predict-proba
                  hmm-score)
         (only-in mlpack/table table->host-matrix)
         (only-in racket/match match-define match-lambda)
         (only-in rackunit check-equal?)
         (only-in "gaussian-fields.rkt" both-types column covariances->host matrix unit)
         (only-in "model-bytes.rkt" setting)
         (only-in "model-probes.rkt" ->data)
         (only-in "twin.rkt" check-near-largest))

(provide answers
         categorical-by-hand
         categorical-fields-with
         categorical-problems
         check-converged-as
         check-parameters-near
         continued
         correlated-far
         dice
         drawn-symbols
         far-covariances
         far-means
         fields
         fit-like
         for-each-start
         gaussian-by-hand
         gaussian-fields-with
         gaussian-problems
         log-likelihood-of
         load-iris
         mixture-by-hand
         mixture-fields-with
         mixture-problems
         n-iter-of
         parameters
         permuted
         rows-in
         starts
         steps
         symbols
         throws)

(define (symbols . values)
  (list->host-vector values #:dtype 'int64))

(define (floats values)
  (list->host-vector (map real->double-flonum values)))

(define steps (column 0 1 0 10 11 10 0 1 1 10))

(define throws (symbols 0 0 0 0 1 1 1 0 0 0 1 1 1 1))

;; covariances holds rows of variances, or a matrix as rows for each state.
(define (gaussian-by-hand covariance-type startprob transmat means covariances)
  (gaussian-hmm-result (floats startprob)
                       (list*->host-matrix transmat)
                       (list*->host-matrix means)
                       (covariances->host (cons covariance-type covariances))
                       #f
                       0
                       -inf.0))

;; A list element of means and of covariances for each state, covariances as above.
(define (mixture-by-hand covariance-type startprob transmat weights means covariances)
  (gmm-hmm-result (floats startprob)
                  (list*->host-matrix transmat)
                  (list*->host-matrix weights)
                  (map list*->host-matrix means)
                  (for/list ([of-state (in-list covariances)])
                    (covariances->host (cons covariance-type of-state)))
                  #f
                  0
                  -inf.0))

(define (categorical-by-hand startprob transmat emissionprob)
  (categorical-hmm-result (floats startprob)
                          (list*->host-matrix transmat)
                          (list*->host-matrix emissionprob)
                          #f
                          0
                          -inf.0))

(define (dice)
  (categorical-by-hand '(0.5 0.5) '((0.8 0.2) (0.2 0.8)) '((0.9 0.1) (0.2 0.8))))

;; The second's exponent has infinite terms of both signs at every ordinary row.
(define far-means '((1 1) (1e200 5e199)))

(define (far-covariances r)
  `(((9 0) (0 9)) ((1 ,r) (,r 1))))

(define (correlated-far startprob #:correlation [r 0.9])
  (gaussian-by-hand 'full startprob '((0.5 0.5) (0.5 0.5)) far-means (far-covariances r)))

(define parameters
  (match-lambda
    [(gaussian-hmm-result startprob transmat means covariances _ _ _)
     (map ->data (list startprob transmat means covariances))]
    [(gmm-hmm-result startprob transmat weights means covariances _ _ _)
     (map ->data (list startprob transmat weights means covariances))]
    [(categorical-hmm-result startprob transmat emissionprob _ _ _)
     (map ->data (list startprob transmat emissionprob))]))

(define stopping
  (match-lambda
    [(or (gaussian-hmm-result _ _ _ _ converged n-iter log-likelihood)
         (gmm-hmm-result _ _ _ _ _ converged n-iter log-likelihood)
         (categorical-hmm-result _ _ _ converged n-iter log-likelihood))
     (list converged n-iter log-likelihood)]))

(define (fields m)
  (append (parameters m) (stopping m)))

(define (n-iter-of m)
  (match-define (list _ n-iter _) (stopping m))
  n-iter)

(define (log-likelihood-of m)
  (match-define (list _ _ log-likelihood) (stopping m))
  log-likelihood)

(define (fit-like m)
  (cond
    [(gaussian-hmm-result? m) gaussian-hmm-fit]
    [(gmm-hmm-result? m) gmm-hmm-fit]
    [else categorical-hmm-fit]))

;; Fits to rows take reg-covar 0, so that a step is the maximum.
(define (continued start X lengths n-iter #:tol [tol 0])
  (define-values (keywords given)
    (if (categorical-hmm-result? start)
        (values '() '())
        (values '(#:reg-covar) '(0))))
  (keyword-apply (fit-like start)
                 keywords
                 given
                 (list X)
                 #:warm-start start
                 #:lengths lengths
                 #:n-iter n-iter
                 #:tol tol))

(define (check-converged-as m converged n-iter)
  (match-define (list our-converged our-n-iter _) (stopping m))
  (check-equal? (list our-converged our-n-iter) (list converged n-iter)))

(define (check-parameters-near got want tolerance)
  (for ([g (in-list (parameters got))]
        [w (in-list (parameters want))])
    (check-near-largest g w tolerance)))

(define (answers m X [lengths #f])
  (define-values (log-probability path) (hmm-decode m X #:lengths lengths))
  (list (->data (hmm-predict m X #:lengths lengths))
        (->data (hmm-predict-proba m X #:lengths lengths))
        log-probability
        (->data path)
        (hmm-score m X #:lengths lengths)))

(define (load-iris)
  (define table (load-dataset-table 'iris))
  (table->host-matrix table #:columns (remove "species" (dataset-table-names table))))

(define (drawn-symbols count n #:seed [seed 1])
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed seed)
    (define-values (drawn _low?)
      (for/fold ([drawn '()]
                 [low? #t])
                ([_ (in-range count)])
        (values (cons (random (if low?
                                  (add1 (quotient n 3))
                                  n))
                      drawn)
                (if (< (random) 0.1)
                    (not low?)
                    low?))))
    (apply symbols drawn)))

(define (starts)
  (define iris (load-iris))
  (append (for*/list ([covariance-type (in-list both-types)]
                      [start (in-list (list (gaussian-hmm-fit iris
                                                              #:n-components 3
                                                              #:covariance-type covariance-type
                                                              #:n-iter 0)
                                            (gmm-hmm-fit iris
                                                         #:n-components 3
                                                         #:n-mix 2
                                                         #:covariance-type covariance-type
                                                         #:n-iter 0)))])
            (list start iris '(50 60 40)))
          (let ([X (drawn-symbols 400 6)])
            (list (list (categorical-hmm-fit X #:n-components 3 #:n-iter 0) X '(150 1 249))))))

(define (for-each-start check)
  (for ([start+X (in-list (starts))])
    (match-define (list start X lengths) start+X)
    (check start X lengths)))

(define (permuted order xs)
  (define v (list->vector xs))
  (for/list ([i (in-list order)])
    (vector-ref v i)))

(define (rows-in state rows states)
  (for/list ([row (in-list rows)]
             [s (in-list states)]
             #:when (equal? s state))
    row))

(define vector-of
  (match-lambda
    ['() (blank-vector 0 'float64)]
    [values (list->host-vector values)]))

(define (common-fields overrides)
  (list (vector-of (setting overrides 'startprob '(0.25 0.75)))
        (matrix (setting overrides 'transmat '((0.5 0.5) (0.25 0.75))))))

(define (stopping-fields overrides)
  (list (setting overrides 'converged #t)
        (setting overrides 'n-iter 2)
        (setting overrides 'log-likelihood -1.0)))

(define (gaussian-fields-with overrides)
  (append (common-fields overrides)
          (list (matrix (setting overrides 'means '((0.0 0.0) (3.0 3.0))))
                (covariances->host (setting overrides
                                            'covariances
                                            '(full ((1.0 0.0) (0.0 1.0)) ((2.0 1.0) (1.0 2.0))))))
          (stopping-fields overrides)))

(define (mixture-fields-with overrides)
  (append (common-fields overrides)
          (list (matrix (setting overrides 'weights '((0.5 0.5) (0.25 0.75))))
                (map matrix (setting overrides 'means '(((0.0 0.0) (3.0 3.0)) ((5.0 0.0) (5.0 2.0)))))
                (map covariances->host
                     (setting overrides
                              'covariances
                              `((full ,unit ((2.0 1.0) (1.0 2.0))) (full ((4.0 0.0) (0.0 9.0))
                                                                         ,unit)))))
          (stopping-fields overrides)))

(define (categorical-fields-with overrides)
  (append (common-fields overrides)
          (list (matrix (setting overrides 'emissionprob '((0.5 0.25 0.25) (0.0 1.0 0.0)))))
          (stopping-fields overrides)))

(define common-problems
  '(("startprob: expected at least 1 element, got 0" (startprob ()))
    ("startprob: expected finite values" (startprob (1.0 +nan.0)))
    ("startprob: expected finite values" (startprob (+inf.0 0.5)))
    ("startprob: expected values of at least 0" (startprob (1.5 -0.5)))
    ("startprob: expected a sum of 1, got 1.5" (startprob (0.5 1.0)))
    ("startprob: expected a sum of 1, got 1.0000001192092896" (startprob (0.5 0.5000001192092896)))
    ("transmat: expected 2 by 2, got 1 by 2" (transmat ((0.5 0.5))))
    ("transmat: expected 2 by 2, got 2 by 3" (transmat ((0.5 0.25 0.25) (0.5 0.25 0.25))))
    ("transmat: expected finite values" (transmat ((0.5 0.5) (+nan.0 1.0))))
    ("transmat: expected values of at least 0" (transmat ((0.5 0.5) (-0.5 1.5))))
    ("transmat: expected a sum of 1 in row 1, got 0.75" (transmat ((0.5 0.5) (0.25 0.5))))
    ("n-iter: expected an exact integer of at least 0, got -1" (n-iter -1))
    ("log-likelihood: expected a number, got +nan.0" (log-likelihood +nan.0))))

;; A message, and the overrides that it refuses.
(define gaussian-problems
  `(,@common-problems
    ("means: expected 2 rows, one for each state, got 1" (means ((0.0 0.0))))
    ("means: expected at least 1 column, got 0" (means (() ())))
    ("means: expected finite values" (means ((0.0 0.0) (0.0 -inf.0))))
    ("covariances: expected one matrix for each state, 2 in all, got 1" (covariances (full ,unit)))
    ("covariances: expected 2 by 2 for state 1, got 1 by 1" (covariances (full ,unit ((1.0)))))
    ("covariances: expected the shape of means, 2 by 2, got 2 by 1" (covariances (diag (1.0) (1.0))))
    ("covariances: expected finite values" (covariances (diag (1.0 1.0) (+inf.0 1.0))))
    ("covariances: state 1 is not symmetric" (covariances (full ,unit ((2.0 1.0) (1.5 2.0)))))
    ("covariances: state 0 is not positive definite" (covariances (full ((1.0 1.0) (1.0 1.0)) ,unit)))
    ("covariances: state 1 is not positive definite" (covariances (diag (1.0 1.0) (0.0 1.0))))))

(define mixture-problems
  `(,@common-problems
    ("weights: expected 2 rows, one for each state, got 1" (weights ((0.5 0.5))))
    ("weights: expected at least 1 column, got 0" (weights (() ())))
    ("weights: expected finite values" (weights ((0.5 0.5) (+nan.0 0.5))))
    ("weights: expected values of at least 0" (weights ((0.5 0.5) (1.5 -0.5))))
    ("weights: expected a sum of 1 in row 1, got 0.75" (weights ((0.5 0.5) (0.5 0.25))))
    ("means: expected 2 matrices, one for each state, got 1" (means (,unit)))
    ("covariances: expected 2 matrices, one for each state, got 3"
     (covariances ((full ,unit ,unit) (full ,unit ,unit) (full ,unit ,unit))))
    ("means: expected 2 by 2 for state 1, got 1 by 2" (means (,unit ((0.0 0.0)))))
    ("means: expected 2 by 2 for state 1, got 2 by 1" (means (,unit ((0.0) (0.0)))))
    ("means: expected 2 by 2 for state 0, got 1 by 2" (means (((0.0 0.0)) ,unit)))
    ("covariances: expected one kind for all states"
     (covariances ((full ,unit ,unit) (diag (1.0 1.0) (1.0 1.0)))))
    ("means: expected at least 1 column, got 0" (means ((() ()) (() ()))))
    ("means: expected finite values" (means (,unit ((0.0 0.0) (0.0 +nan.0)))))
    ("covariances: expected one matrix for each component of state 1, 2 in all, got 1"
     (covariances ((full ,unit ,unit) (full ,unit))))
    ("covariances: expected 2 by 2 for component 1 of state 0, got 1 by 1"
     (covariances ((full ,unit ((1.0))) (full ,unit ,unit))))
    ("covariances: expected the shape of means, 2 by 2, got 2 by 1"
     (covariances ((diag (1.0 1.0) (1.0 1.0)) (diag (1.0) (1.0)))))
    ("covariances: expected finite values"
     (covariances ((diag (1.0 1.0) (1.0 1.0)) (diag (1.0 1.0) (1.0 +inf.0)))))
    ("covariances: component 1 of state 1 is not symmetric"
     (covariances ((full ,unit ,unit) (full ,unit ((2.0 1.0) (1.5 2.0))))))
    ("covariances: component 0 of state 1 is not positive definite"
     (covariances ((full ,unit ,unit) (full ((1.0 1.0) (1.0 1.0)) ,unit))))
    ("covariances: component 1 of state 0 is not positive definite"
     (covariances ((diag (1.0 1.0) (0.0 1.0)) (diag (1.0 1.0) (1.0 1.0)))))))

(define categorical-problems
  `(,@common-problems
    ("emissionprob: expected 2 rows, one for each state, got 1" (emissionprob ((0.5 0.5))))
    ("emissionprob: expected at least 1 column, got 0" (emissionprob (() ())))
    ("emissionprob: expected finite values" (emissionprob ((0.5 0.5) (+inf.0 0.5))))
    ("emissionprob: expected values of at least 0" (emissionprob ((0.5 0.5) (1.5 -0.5))))
    ("emissionprob: expected a sum of 1 in row 0, got 1.25" (emissionprob ((0.5 0.75) (0.5 0.5))))))
