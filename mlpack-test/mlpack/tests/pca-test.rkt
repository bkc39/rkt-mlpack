#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/list argmax take)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define cross (list*->host-matrix '((5 2) (-3 2) (1 3) (1 1))))
(define X (noise 60 5))

(define rows host-matrix->list*)
(define vector-of host-vector->list)

(define (dot u v)
  (apply + (map * u v)))

(test-case "the components are the axes in order of variance"
  (match-define (pca-result components variance ratio singular mean noise-variance) (pca-fit cross))
  (check-close (rows components) '((1 0) (0 1)) 1e-14)
  (check-close (map vector-of (list variance ratio singular mean))
               (list '(32/3 2/3) '(16/17 1/17) (list (sqrt 32) (sqrt 2)) '(1 2))
               1e-14)
  (check-equal? noise-variance 0.0))

(test-case "the components are orthonormal and the largest entry of each is positive"
  (define components (rows (pca-result-components (pca-fit X))))
  (check-close (for/list ([u (in-list components)])
                 (for/list ([v (in-list components)])
                   (dot u v)))
               (for/list ([i (in-range 5)])
                 (for/list ([j (in-range 5)])
                   (if (= i j) 1 0)))
               1e-13)
  (for ([u (in-list components)])
    (check-true (positive? (argmax abs u)))))

(test-case "n-components keeps the first ones and averages the rest"
  (define all (pca-fit X))
  (define some (pca-fit X #:n-components 2))
  (check-equal? (rows (pca-result-components some)) (take (rows (pca-result-components all)) 2))
  (match-define (list a b c d e) (vector-of (pca-result-explained-variance all)))
  (check-equal? (vector-of (pca-result-explained-variance some)) (list a b))
  (check-within (pca-result-noise-variance some) (/ (+ c d e) 3) 1e-15))

(test-case "a float keeps the components that explain more than that share"
  (define (kept share)
    (host-matrix-rows (pca-result-components (pca-fit cross #:n-components share))))
  (check-equal? (map kept '(0.5 0.94 0.95 0.999)) '(1 1 2 2)))

(test-case "every component together restores the rows"
  (for ([Y (in-list (list X (noise 4 9)))])
    (define-values (fit projected) (pca-fit-transform Y))
    (check-equal? (rows projected) (rows (pca-transform fit Y)))
    (check-close (rows (pca-inverse-transform fit projected)) (rows Y) 1e-13)))

(test-case "fits side by side on any number of threads agree"
  (define Y (noise 1000 200))
  (check-threads-agree (lambda () (rows (pca-result-components (pca-fit Y #:n-components 3))))))

(test-case "a parameter set stands for its keywords"
  (define params (pca-params #:n-components 2))
  (check-equal? (host-matrix-rows (pca-result-components (pca-fit X #:params params))) 2)
  (check-equal?
   (host-matrix-rows (pca-result-components (pca-fit X #:params params #:n-components 3)))
   3))

(test-case "a refused call names its argument"
  (define fit (pca-fit X #:n-components 2))
  (define (with-mean mean)
    (pca-result (pca-result-components fit) #f #f #f mean #f))
  (check-refusals
   ["pca-fit: X: expected a host-matrix, got 5" (pca-fit 5)]
   ["pca-fit: X: expected finite values, got +nan.0 at row 1, column 0"
    (pca-fit (list*->host-matrix '((1) (+nan.0))))]
   ["pca-fit: X: expected at least 2 rows" (pca-fit (list*->host-matrix '((1 2))))]
   ["pca-fit: X: every row is the same" (pca-fit (list*->host-matrix '((1 2) (1 2))))]
   ["pca-fit: X: the values vary too little for their squares"
    (pca-fit (list*->host-matrix '((1e-170 0) (0 2e-170) (3e-170 1e-170))))]
   ["pca-fit: X: the values are too large for their squares"
    (pca-fit (list*->host-matrix '((1e200) (0))))]
   ["pca-fit: n-components: expected an exact integer from 1 to 5, got 6"
    (pca-fit X #:n-components 6)]
   ["pca-fit-transform: n-components: expected an exact integer from 1 to 1, got 2"
    (pca-fit-transform (list*->host-matrix '((1) (2) (3))) #:n-components 2)]
   ["pca-fit: n-components: expected a float between 0 and 1, or an exact integer, got 1.0"
    (pca-fit X #:n-components 1.0)]
   ["pca-transform: result: expected a pca-result, got 5" (pca-transform 5 X)]
   ["pca-transform: X: expected 5 columns, got 2" (pca-transform fit cross)]
   ["pca-inverse-transform: X: expected 2 columns, got 5" (pca-inverse-transform fit X)]
   ["pca-transform: X: its scores are not finite"
    (pca-transform fit (list*->host-matrix '((1.7e308 1.7e308 1.7e308 1.7e308 1.7e308))))]
   ["pca-transform: result: mean: expected a float64 host-vector, got '(1 2)"
    (pca-transform (with-mean '(1 2)) X)]
   ["pca-transform: result: mean: expected 5 elements, got 1"
    (pca-transform (with-mean (list->host-vector '(1.0))) X)]))
