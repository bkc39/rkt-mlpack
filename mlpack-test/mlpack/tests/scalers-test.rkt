#lang racket/base

(require mlpack/core
         mlpack/preprocessing
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise)
         (only-in "private/twin.rkt" check-close))

(define X (list*->host-matrix '((1 -8 5) (3 4 5) (5 1 5))))
(define pair (list*->host-matrix '((1 5) (3 5))))

(define rows host-matrix->list*)

(define (check-vectors vectors lists)
  (check-equal? (map host-vector->list vectors) lists))

(test-case "a standard scaler centres, then divides by the standard deviation"
  (define-values (fit scaled) (standard-scaler-fit-transform pair))
  (match-define (standard-scaler-result mean scale _) fit)
  (check-vectors (list mean scale) '((2.0 5.0) (1.0 1.0)))
  (check-equal? (rows scaled) '((-1.0 0.0) (1.0 0.0))))

(test-case "a standard scaler can leave out either step"
  (define Y (list*->host-matrix '((1) (5))))
  (define (scaled with-mean with-std)
    (define fit (standard-scaler-fit Y #:with-mean with-mean #:with-std with-std))
    (check-vectors (list (standard-scaler-result-mean fit)) '((3.0)))
    (check-equal? (and (standard-scaler-result-scale fit) #t) with-std)
    (define there (standard-scaler-transform fit Y))
    (check-equal? (rows (standard-scaler-inverse-transform fit there)) (rows Y))
    (rows there))
  (check-equal? (scaled #t #f) '((-2.0) (2.0)))
  (check-equal? (scaled #f #t) '((0.5) (2.5)))
  (check-equal? (scaled #f #f) (rows Y)))

(test-case "a min-max scaler moves every column onto the range, or a constant one to its start"
  (define-values (fit scaled) (min-max-scaler-fit-transform X #:feature-range '(-1 3)))
  (match-define (min-max-scaler-result data-min data-max scale min) fit)
  (check-vectors (list data-min data-max) '((1.0 -8.0 5.0) (5.0 4.0 5.0)))
  (check-close (host-vector->list scale) '(1.0 1/3 4.0) 1e-14)
  (check-close (host-vector->list min) '(-2.0 5/3 -21.0) 1e-14)
  (check-close (rows scaled) '((-1.0 -1.0 -1.0) (1.0 3.0 -1.0) (3.0 2.0 -1.0)) 1e-14))

(test-case "a max-abs scaler divides by the largest magnitude"
  (define-values (fit scaled) (max-abs-scaler-fit-transform X))
  (check-vectors (list (max-abs-scaler-result-scale fit)) '((5.0 8.0 5.0)))
  (check-equal? (rows scaled) '((0.2 -1.0 1.0) (0.6 0.5 1.0) (1.0 0.125 1.0))))

(test-case "an inverse restores rows that the fit did not see"
  (define seen (noise 200 4))
  (define new (list*->host-matrix '((2 -3 0.5 1e6) (0 0 0 0))))
  (define (check-inverse fit transform inverse-transform)
    (define scaled (transform fit new))
    (check-not-equal? (rows scaled) (rows new))
    (check-close (rows (inverse-transform fit scaled)) (rows new) 1e-12))
  (check-inverse (standard-scaler-fit seen)
                 standard-scaler-transform
                 standard-scaler-inverse-transform)
  (check-inverse (min-max-scaler-fit seen) min-max-scaler-transform min-max-scaler-inverse-transform)
  (check-inverse (max-abs-scaler-fit seen) max-abs-scaler-transform max-abs-scaler-inverse-transform))

(test-case "centring alone takes values whose squares overflow"
  (define-values (_ centred)
    (standard-scaler-fit-transform (list*->host-matrix '((3e160) (1e160))) #:with-std #f))
  (check-close (rows centred) '((1e160) (-1e160))))

(test-case "a transform leaves its input alone"
  (define before (rows X))
  (standard-scaler-transform (standard-scaler-fit X) X)
  (check-equal? (rows X) before))

(test-case "a parameter set stands for its keywords"
  (define centre (standard-scaler-params #:with-std #f))
  (check-false (standard-scaler-result-scale (standard-scaler-fit X #:params centre)))
  (check-not-false (standard-scaler-result-scale
                    (standard-scaler-fit X #:params centre #:with-std #t)))
  (define wide (min-max-scaler-params #:feature-range '(0 10)))
  (check-equal? (host-vector->list (min-max-scaler-result-scale (min-max-scaler-fit pair
                                                                                    #:params wide)))
                '(5.0 10.0)))

(test-case "a refused scaling names its argument"
  (define fit (standard-scaler-fit X))
  (define huge (list*->host-matrix '((-1.7e308) (1.7e308))))
  (define close (list*->host-matrix '((0) (1e-320))))
  (define tiny (max-abs-scaler-fit (list*->host-matrix '((1e-300)))))
  (check-refusals
   ["standard-scaler-fit: X: expected a host-matrix, got 5" (standard-scaler-fit 5)]
   ["max-abs-scaler-fit: X: expected finite values, got +nan.0 at row 1, column 0"
    (max-abs-scaler-fit (list*->host-matrix '((1) (+nan.0))))]
   ["standard-scaler-fit: X: the values are too large for their squares" (standard-scaler-fit huge)]
   ["min-max-scaler-fit: X: a column's range is too large or too small for feature-range"
    (min-max-scaler-fit huge)]
   ["min-max-scaler-fit: X: a column's range is too large or too small for feature-range"
    (min-max-scaler-fit close)]
   ["min-max-scaler-fit: feature-range: expected a list of two finite reals, the lower first, got '(1 0)"
    (min-max-scaler-fit X #:feature-range '(1 0))]
   ["min-max-scaler-fit: feature-range: expected a list of two finite reals, the lower first, got '(0 +inf.0)"
    (min-max-scaler-fit X #:feature-range '(0 +inf.0))]
   ["min-max-scaler-fit: feature-range: expected a list of two finite reals, the lower first, got '(1 100000000000000000001/100000000000000000000)"
    (min-max-scaler-fit X #:feature-range (list 1 (+ 1 (expt 10 -20))))]
   ["min-max-scaler-fit: feature-range: expected a list of two finite reals, the lower first, got '(-1e+308 1e+308)"
    (min-max-scaler-fit X #:feature-range '(-1e308 1e308))]
   ["min-max-scaler-fit-transform: feature-range: expected a list of two finite reals, the lower first, got 1"
    (min-max-scaler-fit-transform X #:feature-range 1)]
   ["min-max-scaler-transform: result: expected a min-max-scaler-result, got 5"
    (min-max-scaler-transform 5 X)]
   ["standard-scaler-transform: X: expected a host-matrix, got 5" (standard-scaler-transform fit 5)]
   ["standard-scaler-transform: X: expected the 3 columns of the fit, got 2"
    (standard-scaler-transform fit pair)]
   ["standard-scaler-transform: X: expected the 3 columns of the fit, got 2"
    (standard-scaler-transform (standard-scaler-fit X #:with-mean #f #:with-std #f) pair)]
   ["standard-scaler-inverse-transform: result: expected a float64 host-vector, got '(1 2 3)"
    (standard-scaler-inverse-transform (standard-scaler-result '(1 2 3) #f #t) X)]
   ["max-abs-scaler-transform: X: expected finite values, got +inf.0 at row 0, column 0"
    (max-abs-scaler-transform tiny (list*->host-matrix '((+inf.0))))]
   ["max-abs-scaler-transform: X: the scaled values are not finite"
    (max-abs-scaler-transform tiny (list*->host-matrix '((1e300))))]))
