#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define X (list*->host-matrix '((2 1) (2 -1) (2 1) (2 -1))))

(define rows host-matrix->list*)
(define vector-of host-vector->list)

(define (components-of fit)
  (rows (tsvd-result-components fit)))

(test-case "the components are the singular vectors of the rows, uncentred"
  (define-values (fit scores) (tsvd-fit-transform X))
  (match-define (tsvd-result components variance ratio singular) fit)
  (check-close (rows components) '((1 0) (0 1)) 1e-14)
  (check-close (map vector-of (list variance ratio singular)) '((0 1) (0 1) (4 2)) 1e-14)
  (check-close (rows scores) (rows X) 1e-14)
  (check-equal? (rows scores) (rows (tsvd-transform fit X))))

(test-case "rows built from two components are restored from two"
  (match-define (list u v) (rows (noise 2 30)))
  (define low-rank
    (for/list ([weights (in-list (rows (noise 50 2)))])
      (match-define (list a b) weights)
      (for/list ([x (in-list u)]
                 [y (in-list v)])
        (+ (* a x) (* b y)))))
  (define Y (list*->host-matrix low-rank))
  (define-values (fit scores) (tsvd-fit-transform Y))
  (check-close (rows (tsvd-inverse-transform fit scores)) low-rank 1e-12)
  (match-define (list _ _ third)
    (vector-of (tsvd-result-singular-values (tsvd-fit Y #:n-components 3))))
  (check-within third 0.0 1e-12))

(test-case "more iterations come closer to the largest singular value"
  (define Y (noise 400 200))
  (define (largest n-iter)
    (define fit (tsvd-fit Y #:n-components 5 #:n-iter n-iter #:n-oversamples 0))
    (host-vector-ref (tsvd-result-singular-values fit) 0))
  (check-true (< (largest 0) (largest 1) (* (largest 20) (add1 1e-12)))))

(test-case "a seed repeats a fit and another seed gives another"
  (define Y (noise 400 200))
  (define (fit seed)
    (components-of (tsvd-fit Y #:n-iter 1 #:random-state seed)))
  (check-equal? (fit 3) (fit 3))
  (check-not-equal? (fit 3) (fit 4)))

(test-case "fits side by side on any number of threads agree"
  (define Y (noise 4000 60))
  (check-threads-agree (lambda () (components-of (tsvd-fit Y #:n-iter 1)))))

(test-case "a parameter set stands for its keywords"
  (define params (tsvd-params #:n-components 1))
  (check-equal? (length (components-of (tsvd-fit X #:params params))) 1)
  (check-equal? (length (components-of (tsvd-fit X #:params params #:n-components 2))) 2))

(test-case "a refused call names its argument"
  (define fit (tsvd-fit X))
  (define narrow (list*->host-matrix '((1) (2))))
  (check-refusals
   ["tsvd-fit: X: expected a host-matrix, got 5" (tsvd-fit 5)]
   ["tsvd-fit: X: expected finite values, got -inf.0 at row 0, column 1"
    (tsvd-fit (list*->host-matrix '((1 -inf.0) (2 3))))]
   ["tsvd-fit: X: the values are too large for their squares"
    (tsvd-fit (list*->host-matrix '((1e200 0) (0 1))))]
   ["tsvd-fit: n-components: expected an exact integer from 1 to 2, got 3"
    (tsvd-fit X #:n-components 3)]
   ["tsvd-fit: n-components: expected an exact integer from 1 to 1, got 2" (tsvd-fit narrow)]
   ["tsvd-fit: n-iter: expected an exact integer of at least 0, got -1" (tsvd-fit X #:n-iter -1)]
   ["tsvd-fit: n-oversamples: expected an exact integer of at least 0, got 1.5"
    (tsvd-fit X #:n-oversamples 1.5)]
   ["tsvd-fit-transform: random-state: expected an exact integer of at least 0, got #f"
    (tsvd-fit-transform X #:random-state #f)]
   ["tsvd-transform: result: expected a tsvd-result, got 5" (tsvd-transform 5 X)]
   ["tsvd-transform: X: expected 2 columns, got 1" (tsvd-transform fit narrow)]
   ["tsvd-inverse-transform: X: expected 2 columns, got 1" (tsvd-inverse-transform fit narrow)]))
