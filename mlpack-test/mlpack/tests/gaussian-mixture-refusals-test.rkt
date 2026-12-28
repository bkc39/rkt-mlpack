#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/array blank-matrix)
         (only-in mlpack/core/private/native most-threads)
         mlpack/mixture
         (only-in mlpack/mixture/private/gaussians gaussians-problem)
         (only-in racket/list make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-refusals noise)
         (only-in "private/mixtures.rkt" by-hand column fields fields-with problems two-groups))

(define both-types '(full diag))

(define (one-group covariance-type)
  (by-hand covariance-type
           '(1)
           '((0 0))
           (case covariance-type
             [(diag) '((1 1))]
             [else '(((1 0) (0 1)))])))

(define too-little
  "gaussian-mixture-fit: X: a component has too little variance, even with reg-covar")

(test-case "a fit refuses each wrong argument"
  (define X (noise 10 2))
  (define start (one-group 'diag))
  (define short (make-string 3 #\x))
  (check-refusals
   ["gaussian-mixture-fit: X: expected a host-matrix, got '((0.0))" (gaussian-mixture-fit '((0.0)))]
   ["gaussian-mixture-fit: X: expected at least 2 rows, got 1" (gaussian-mixture-fit (column 1))]
   ["gaussian-mixture-fit: X: expected at least 1 column, got 0"
    (gaussian-mixture-fit (blank-matrix 2 0))]
   ["gaussian-mixture-fit: warm-start: expected a gaussian-mixture-result or #f, got \"xxx\""
    (gaussian-mixture-fit X #:warm-start short)]
   ["gaussian-mixture-fit: X: expected 2 columns, got 1"
    (gaussian-mixture-fit two-groups #:warm-start start)]
   ["gaussian-mixture-fit: n-components: expected 1, the components of warm-start, got 2"
    (gaussian-mixture-fit X #:warm-start start #:n-components 2)]
   ["gaussian-mixture-fit: n-components: expected 2, the components of warm-start, got 1"
    (gaussian-mixture-fit two-groups
                          #:params (gaussian-mixture-params #:tol 1e-8)
                          #:warm-start (by-hand 'full '(1/2 1/2) '((0) (12)) '(((1)) ((1)))))]
   ["gaussian-mixture-fit: n-components: expected an exact integer from 1 to 10, got 11"
    (gaussian-mixture-fit X #:n-components 11)]
   ["gaussian-mixture-fit: n-components: expected an exact integer from 1 to 10, got 0"
    (gaussian-mixture-fit X #:n-components 0)]
   ["gaussian-mixture-fit: covariance-type: expected one of diag, full, got 'tied"
    (gaussian-mixture-fit X #:covariance-type 'tied)]
   ["gaussian-mixture-fit: covariance-type: expected diag, the type of warm-start, got full"
    (gaussian-mixture-fit X #:warm-start start #:covariance-type 'full)]
   ["gaussian-mixture-fit: tol: expected a finite real of at least 0, got -1"
    (gaussian-mixture-fit X #:tol -1)]
   ["gaussian-mixture-fit: tol: expected a finite real of at least 0, got +inf.0"
    (gaussian-mixture-fit X #:tol +inf.0)]
   ["gaussian-mixture-fit: reg-covar: expected a finite real of at least 0, got -1"
    (gaussian-mixture-fit X #:reg-covar -1)]
   ["gaussian-mixture-fit: max-iter: expected an exact integer of at least 0, got -1"
    (gaussian-mixture-fit X #:max-iter -1)]
   ["gaussian-mixture-fit: random-state: expected an exact integer of at least 0, got -1"
    (gaussian-mixture-fit X #:random-state -1)]))

(test-case "a fit refuses values it cannot compute with"
  (for* ([covariance-type (in-list both-types)]
         [warm-start (in-list (list #f (one-group covariance-type)))])
    (define (fit . rows)
      (gaussian-mixture-fit (list*->host-matrix rows)
                            #:warm-start warm-start
                            #:covariance-type covariance-type))
    (check-refusals ["gaussian-mixture-fit: X: expected finite values, got +nan.0 at row 1, column 0"
                     (fit '(0 1) '(+nan.0 1) '(+inf.0 2))]
                    ["gaussian-mixture-fit: X: expected finite values, got +inf.0 at row 0, column 1"
                     (fit '(0 +inf.0) '(0 1))]
                    ["gaussian-mixture-fit: X: expected finite values, got -inf.0 at row 2, column 0"
                     (fit '(0 1) '(1 1) '(-inf.0 1))]
                    ["gaussian-mixture-fit: X: the values are too large for their squared distances"
                     (fit '(0 1) '(1e160 1) '(0 2))])))

(test-case "a component without variance is refused, and a larger reg-covar accepts it"
  (define repeats (column 0 0 5))
  (define constant (list*->host-matrix '((1 0) (2 0) (4 0) (8 0))))
  (for ([covariance-type (in-list both-types)])
    (define (fit X k reg-covar)
      (gaussian-mixture-fit X
                            #:n-components k
                            #:covariance-type covariance-type
                            #:reg-covar reg-covar))
    (check-refusals [too-little (fit repeats 2 0)] [too-little (fit constant 1 0)])
    (check-true (gaussian-mixture-result? (fit repeats 2 1e-6)))
    (check-true (gaussian-mixture-result? (fit constant 1 1e-6)))
    (check-refusals ["gaussian-mixture-fit: reg-covar: the value is too large for the variances of X"
                     (fit (column 0 1e153) 1 1.797e308)])))

(test-case "a component left without variance by a step is refused"
  (for ([covariance-type (in-list both-types)]
        [spread (in-list '((((1)) ((1))) ((1) (1))))])
    (define start (by-hand covariance-type '(1/2 1/2) '((0) (1000)) spread))
    (define X (column 0 1 2 1000))
    (check-refusals [too-little (gaussian-mixture-fit X #:warm-start start #:reg-covar 0)])
    (check-true (gaussian-mixture-result? (gaussian-mixture-fit X #:warm-start start)))))

(test-case "a refused fit leaves one beside it as it was"
  (define X (noise 2000 3))
  (define (fit)
    (fields (gaussian-mixture-fit X #:n-components 3)))
  (define (refusal)
    (with-handlers ([exn:fail:mlpack? exn-message])
      (gaussian-mixture-fit (column 0 0 5) #:n-components 2 #:reg-covar 0)))
  (define wanted (fit))
  (define beside (thread #:keep 'results fit))
  (define refused (thread #:keep 'results refusal))
  (check-equal? (thread-wait beside) wanted)
  (check-equal? (thread-wait refused) too-little))

(test-case "a sample that no component of a start reaches is refused"
  (for ([covariance-type (in-list both-types)]
        [spread (in-list '((((1)) ((1))) ((1) (1))))])
    (define far (by-hand covariance-type '(1/2 1/2) '((1e200) (1e200)) spread))
    (define half (by-hand covariance-type '(1 0) '((1e200) (0)) spread))
    (define message "gaussian-mixture-fit: X: row 0 is too far from every component of warm-start")
    (check-refusals [message (gaussian-mixture-fit two-groups #:warm-start far)]
                    [message (gaussian-mixture-fit two-groups #:warm-start half)]))
  (define overflowing (by-hand 'diag '(1) '((1e200)) '((1e300))))
  (check-refusals ["gaussian-mixture-fit: X: row 0 is too far from every component of warm-start"
                   (gaussian-mixture-fit two-groups #:warm-start overflowing)]))

(test-case "a prediction refuses a wrong result, X or number of samples"
  (define fitted (one-group 'full))
  (define X (noise 3 2))
  (check-all-refusals
   (for*/list ([(ask name)
                (in-hash (hash gaussian-mixture-predict "gaussian-mixture-predict"
                               gaussian-mixture-predict-proba "gaussian-mixture-predict-proba"
                               gaussian-mixture-score-samples "gaussian-mixture-score-samples"))]
               [row (in-list (list (list "result: expected a gaussian-mixture-result, got 7" 7 X)
                                   (list "X: expected a host-matrix, got 7" fitted 7)
                                   (list "X: expected 2 columns, got 1" fitted two-groups)
                                   (list "X: expected finite values, got +nan.0 at row 1, column 0"
                                         fitted
                                         (list*->host-matrix '((0 0) (+nan.0 0))))))])
     (match-define (list message result asked) row)
     (cons (string-append name ": " message) (lambda () (ask result asked)))))
  (check-refusals
   ["gaussian-mixture-sample: result: expected a gaussian-mixture-result, got 7"
    (gaussian-mixture-sample 7)]
   ["gaussian-mixture-sample: n-samples: expected an exact integer of at least 1, got 0"
    (gaussian-mixture-sample fitted 0)]
   [(string-append "gaussian-mixture-sample: random-state: "
                   "expected an exact integer of at least 0, got -1")
    (gaussian-mixture-sample fitted #:random-state -1)]))

(test-case "a prediction names the first sample out of every component's reach, on any threads"
  ;; Wide enough for eight threads.
  (define cols 45)
  (define near (make-list cols 0.5))
  (define beyond (make-list cols 1e200))
  (define X
    (list*->host-matrix (for/list ([row (in-range 3000)])
                          (if (memv row '(700 2900)) beyond near))))
  (for* ([threads (in-list (list 1 (min 8 most-threads)))]
         [covariance-type (in-list both-types)])
    (define fitted (gaussian-mixture-fit (noise 100 cols) #:covariance-type covariance-type))
    (parameterize ([current-thread-count threads])
      (check-refusals ["gaussian-mixture-predict: X: row 700 is too far from every component"
                       (gaussian-mixture-predict fitted X)]
                      ["gaussian-mixture-predict-proba: X: row 700 is too far from every component"
                       (gaussian-mixture-predict-proba fitted X)]))))

(define (check-result-refusals . rows)
  (check-all-refusals (for/list ([row (in-list rows)])
                        (match-define (list message make) row)
                        (cons (string-append "gaussian-mixture-result: " message) make))))

(test-case "a result made by hand whose parameters are wrong or disagree is refused where it is made"
  (check-true (gaussian-mixture-result? (apply gaussian-mixture-result (fields-with '()))))
  (apply check-result-refusals
         (for/list ([problem (in-list problems)])
           (match-define (cons message overrides) problem)
           (list message (lambda () (apply gaussian-mixture-result (fields-with overrides)))))))

(test-case "a result made by hand with a field of another kind is refused where it is made"
  (define mistyped "expected float64 arrays, a boolean, a count and a flonum")
  (define neither "covariances: expected a float64 host-matrix, or a list of them")
  (define whole-numbers (blank-matrix 2 2 'int64))
  (match-define (list weights means covariances converged n-iter lower-bound) (fields-with '()))
  (define ((made . given))
    (apply gaussian-mixture-result given))
  (check-result-refusals
   (list mistyped (made '(0.5 0.5) means covariances converged n-iter lower-bound))
   (list mistyped (made weights whole-numbers covariances converged n-iter lower-bound))
   (list mistyped (made weights means covariances 1 n-iter lower-bound))
   (list mistyped (made weights means covariances converged 1.0 lower-bound))
   (list mistyped (made weights means covariances converged n-iter -1))
   (list neither (made weights means 5 converged n-iter lower-bound))
   (list neither (made weights means whole-numbers converged n-iter lower-bound))
   (list neither (made weights means (list means 5) converged n-iter lower-bound))
   (list "n-iter: expected an exact integer of at least 0, got -1"
         (made weights means covariances converged -1 lower-bound))))

(test-case "the check of means and covariances calls a Gaussian what its caller does"
  (define means (list*->host-matrix '((0.0 0.0) (1.0 1.0))))
  (define unit (list*->host-matrix '((1.0 0.0) (0.0 1.0))))
  (define (problem count covariances)
    (gaussians-problem count means covariances #:noun "state"))
  (check-false (problem 2 (list unit unit)))
  (check-equal? (problem 3 (list unit unit)) "means: expected 3 rows, one for each state, got 2")
  (check-equal? (problem 2 (list unit)) "covariances: expected one matrix for each state, 2 in all, got 1")
  (check-equal? (problem 2 (list unit (column 1)))
                "covariances: expected 2 by 2 for state 1, got 1 by 1")
  (check-equal? (problem 2 (list unit means)) "covariances: state 1 is not symmetric")
  (check-equal? (problem 2 (list*->host-matrix '((1.0 1.0) (0.0 1.0))))
                "covariances: state 1 is not positive definite"))
