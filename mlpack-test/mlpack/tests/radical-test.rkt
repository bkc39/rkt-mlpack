#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define rows host-matrix->list*)

(define sources (rows (noise 400 2)))

(define mixture-whitening-leaves-turned
  (list*->host-matrix (for/list ([source (in-list sources)])
                        (match-define (list a b) source)
                        (list (+ (* 3 a) b 5) (- (* 2 b) a 1)))))

(define X mixture-whitening-leaves-turned)

(define (column table i)
  (map (lambda (row) (list-ref row i)) table))

(define (covariance xs ys)
  (define n (length xs))
  (define (centred signal)
    (define mean (/ (apply + signal) n))
    (map (lambda (x) (- x mean)) signal))
  (/ (apply + (map * (centred xs) (centred ys))) (sub1 n)))

(define (correlation xs ys)
  (/ (covariance xs ys) (sqrt (* (covariance xs xs) (covariance ys ys)))))

(define-values (fit scores) (radical-fit-transform X #:replicates 10))

(test-case "each source comes back as one component"
  (define found (rows scores))
  (define matches
    (for/list ([i (in-range 2)])
      (for/list ([j (in-range 2)])
        (> (abs (correlation (column sources i) (column found j))) 0.99))))
  (check-not-false (member matches '(((#t #f) (#f #t)) ((#f #t) (#t #f))))))

(test-case "the components are uncorrelated with variance 1"
  (define found (rows scores))
  (check-close (for*/list ([i (in-range 2)]
                           [j (in-range 2)])
                 (covariance (column found i) (column found j)))
               '(1 0 0 1)))

(test-case "the mixing matrix takes the sources back"
  (check-close (rows (radical-inverse-transform fit scores)) (rows X))
  (check-equal? (rows scores) (rows (radical-transform fit X)))
  (match-define (radical-result components mixing mean) fit)
  (check-close (for*/list ([row (in-list (rows components))]
                           [i (in-range 2)])
                 (apply + (map * row (column (rows mixing) i))))
               '(1 0 0 1))
  (check-close (host-vector->list mean)
               (for/list ([i (in-range 2)])
                 (/ (apply + (column (rows X) i)) 400))))

(test-case "one column is only scaled"
  (define-values (_ alone) (radical-fit-transform (list*->host-matrix '((1) (2) (3)))))
  (check-close (rows alone) '((-1) (0) (1))))

(test-case "a seed repeats a fit and another seed gives another"
  (define (components seed)
    (rows (radical-result-components
           (radical-fit X #:replicates 1 #:noise-std-dev 1 #:random-state seed))))
  (check-equal? (components 3) (components 3))
  (check-not-equal? (components 3) (components 4)))

(test-case "fits side by side on any number of threads agree"
  (check-threads-agree (lambda () (rows (radical-result-components (radical-fit X #:replicates 2))))))

(test-case "a parameter set stands for its keywords"
  (define params (radical-params #:replicates 10))
  (check-equal? (rows (radical-result-components (radical-fit X #:params params)))
                (rows (radical-result-components fit))))

(test-case "a refused call names its argument"
  (check-refusals
   ["radical-fit: X: expected a host-matrix, got 5" (radical-fit 5)]
   ["radical-fit: X: the columns must be linearly independent and of similar scale"
    (radical-fit (list*->host-matrix '((1 2) (2 4) (5 10))))]
   ["radical-fit: X: the columns must be linearly independent and of similar scale"
    (radical-fit (list*->host-matrix '((1 2e-9) (2 5e-9) (5 1e-9))))]
   ["radical-fit: noise-std-dev: expected a finite real of at least 0, got -1"
    (radical-fit X #:noise-std-dev -1)]
   ["radical-fit: replicates: expected an exact integer of at least 1, got 0"
    (radical-fit X #:replicates 0)]
   ["radical-fit: angles: expected an exact integer of at least 1, got 0" (radical-fit X #:angles 0)]
   ["radical-fit: sweeps: expected an exact integer of at least 1, got 0" (radical-fit X #:sweeps 0)]
   ["radical-fit-transform: random-state: expected an exact integer of at least 0, got #f"
    (radical-fit-transform X #:random-state #f)]
   ["radical-transform: result: expected a radical-result, got 5" (radical-transform 5 X)]
   ["radical-transform: X: expected 2 columns, got 1"
    (radical-transform fit (list*->host-matrix '((1))))]
   ["radical-inverse-transform: X: expected 2 columns, got 1"
    (radical-inverse-transform fit (list*->host-matrix '((1))))]))
