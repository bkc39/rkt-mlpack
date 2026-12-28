#lang racket/base

(require (only-in mlpack/core list*->host-matrix list->host-vector)
         (only-in mlpack/core/private/array blank-matrix)
         (only-in mlpack/mixture
                  gaussian-mixture-fit
                  gaussian-mixture-predict
                  gaussian-mixture-predict-proba
                  gaussian-mixture-result
                  gaussian-mixture-score-samples)
         (only-in racket/match match match-define match-lambda)
         (only-in "model-bytes.rkt" setting)
         (only-in "model-probes.rkt" ->data))

(provide both-types
         by-hand
         column
         far-starts
         fields
         fields-with
         parameters
         predictions
         problems
         two-groups
         unit-spreads
         with-correlated)

(define both-types '(full diag))

;; The covariances of two components on a line, for each of both-types.
(define unit-spreads '((((1)) ((1))) ((1) (1))))

(define (column . values)
  (list*->host-matrix (map list values)))

(define two-groups (column 0 1 2 10 11 12))

;; list*->host-matrix refuses rows without a column.
(define matrix
  (match-lambda
    [(and rows (cons '() _)) (blank-matrix (length rows) 0)]
    [rows (list*->host-matrix rows)]))

(define (fields-with overrides)
  (define (value-of key default)
    (setting overrides key default))
  (list (list->host-vector (value-of 'weights '(0.25 0.75)))
        (matrix (value-of 'means '((0.0 0.0) (3.0 3.0))))
        (match (value-of 'covariances '(full ((1.0 0.0) (0.0 1.0)) ((2.0 1.0) (1.0 2.0))))
          [(cons 'full matrices) (map list*->host-matrix matrices)]
          [(cons 'diag rows) (list*->host-matrix rows)])
        (value-of 'converged #t)
        (value-of 'n-iter 2)
        (value-of 'lower-bound -1.0)))

(define unit '((1.0 0.0) (0.0 1.0)))

(define problems
  `(("weights: expected at least 1 element, got 0" (weights ()))
    ("weights: expected finite values, got +nan.0 at element 1" (weights (1.0 +nan.0)))
    ("weights: expected finite values, got +inf.0 at element 0" (weights (+inf.0 0.5)))
    ("weights: expected values of at least 0, got -0.5 at element 1" (weights (1.5 -0.5)))
    ("weights: expected a sum of 1, got 1.5" (weights (0.5 1.0)))
    ("weights: expected a sum of 1, got 1.0000001192092896" (weights (0.5 0.5000001192092896)))
    ("means: expected 2 rows, one for each component, got 1" (means ((0.0 0.0))))
    ("means: expected at least 1 column, got 0" (means (() ())))
    ("means: expected finite values" (means ((0.0 0.0) (0.0 -inf.0))))
    ("covariances: expected one matrix for each component, 2 in all, got 1"
     (covariances (full ,unit)))
    ("covariances: expected one matrix for each component, 1 in all, got 0" (weights (1.0))
                                                                            (means ((0.0 0.0)))
                                                                            (covariances (full)))
    ("covariances: expected 2 by 2 for component 1, got 1 by 1" (covariances (full ,unit ((1.0)))))
    ("covariances: expected 2 by 2 for component 0, got 2 by 1" (covariances (full ((1.0) (1.0))
                                                                                   ,unit)))
    ("covariances: expected the shape of means, 2 by 2, got 2 by 1" (covariances (diag (1.0) (1.0))))
    ("covariances: expected the shape of means, 2 by 2, got 1 by 2" (covariances (diag (1.0 1.0))))
    ("covariances: expected finite values" (covariances (full ,unit ((1.0 +nan.0) (+nan.0 1.0)))))
    ("covariances: expected finite values" (covariances (diag (1.0 1.0) (+inf.0 1.0))))
    ("covariances: component 1 is not symmetric"
     (covariances (full ,unit ((2.0 1.0) (1.0000000000000002 2.0)))))
    ("covariances: component 0 is not positive definite" (covariances (full ((1.0 1.0) (1.0 1.0))
                                                                            ,unit)))
    ("covariances: component 1 is not positive definite" (covariances (full ,unit
                                                                            ((-1.0 0.0) (0.0 1.0)))))
    ("covariances: component 1 is not positive definite"
     (covariances (full ,unit ((1e-320 0.0) (0.0 1.0)))))
    ("covariances: component 0 is not positive definite" (covariances (diag (1.0 0.0) (1.0 1.0))))
    ("covariances: component 1 is not positive definite" (covariances (diag (1.0 1.0) (1e-320 1.0))))
    ("covariances: component 1 is not positive definite" (covariances (diag (1.0 1.0) (-1.0 1.0))))
    ("lower-bound: expected a number, got +nan.0" (lower-bound +nan.0))))

;; covariances holds rows of variances, or a matrix as rows for each component.
(define (by-hand covariance-type weights means covariances)
  (gaussian-mixture-result (list->host-vector (map real->double-flonum weights))
                           (list*->host-matrix means)
                           (case covariance-type
                             [(diag) (list*->host-matrix covariances)]
                             [else (map list*->host-matrix covariances)])
                           #f
                           0
                           -inf.0))

(define (with-correlated weights means variances correlation)
  (define matrices
    (for/list ([v (in-list variances)]
               [r (in-list (list 0 correlation))])
      (define shared (* r v))
      `((,v ,shared) (,shared ,v))))
  (by-hand 'full weights means matrices))

;; Samples, and a start whose log densities at them round by about 1 or overflow.
(define (far-starts)
  (define shifted (column 1000000 1000001 1000002 1000010 1000011 1000012))
  (define plane (list*->host-matrix '((0 0) (1 2) (2 1) (3 3) (4 1) (1 5))))
  (define wide
    (list*->host-matrix '((1e153 5e152) (1.1e153 5e152) (0 0) (0.1 0.1) (0.2 0.1) (0.1 0.3))))
  (append
   (list (list shifted (gaussian-mixture-fit two-groups #:n-components 2 #:reg-covar 1000)))
   (for*/list ([mean (in-list '(1e5 1e6 1e8))]
               [variance (in-list '(1 1e-6))]
               [(covariance-type spread) (in-parallel '(full diag)
                                                      (list `((,variance)) (list variance)))])
     (define start (by-hand covariance-type '(1/2 1/2) `((,mean) (,mean)) (list spread spread)))
     (list two-groups start))
   (for/list ([weights (in-list '((1/2 1/2) (1 0)))])
     (list plane (with-correlated weights '((1 1) (1e200 5e199)) '(9 1) 0.9)))
   (list (list wide (with-correlated '(1/2 1/2) '((0 0) (0 0)) '(1e305 1) (- 1 (expt 2.0 -30)))))))

(define (parameters m)
  (match-define (gaussian-mixture-result weights means covariances _ _ _) m)
  (map ->data (list weights means covariances)))

(define (fields m)
  (match-define (gaussian-mixture-result _ _ _ converged n-iter lower-bound) m)
  (append (parameters m) (list converged n-iter lower-bound)))

(define (predictions m X)
  (for/list ([ask (in-list (list gaussian-mixture-predict
                                 gaussian-mixture-predict-proba
                                 gaussian-mixture-score-samples))])
    (->data (ask m X))))
