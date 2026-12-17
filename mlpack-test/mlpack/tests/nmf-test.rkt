#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define rank-two '((1 2 0) (2 4 0) (0 1 3) (1 3 3) (0 2 6)))

(define X (list*->host-matrix rank-two))

(define rows host-matrix->list*)

(define (nonnegative? matrix)
  (for*/and ([row (in-list (rows matrix))]
             [x (in-list row)])
    (>= x 0)))

(define (distance A B)
  (sqrt (for*/fold ([sum 0.0])
                   ([(a b) (in-parallel (rows A) (rows B))]
                    [(x y) (in-parallel a b)])
          (+ sum (expt (- x y) 2)))))

(test-case "rows built from two components are restored, with no negative part"
  (for ([solver (in-list '(mu als))])
    (define-values (fit scores)
      (nmf-fit-transform X #:n-components 2 #:solver solver #:tol 0 #:max-iter 5000))
    (match-define (nmf-result components err n-iter) fit)
    (check-true (nonnegative? components))
    (check-true (nonnegative? scores))
    (check-equal? n-iter 5000)
    (check-close (rows (nmf-inverse-transform fit scores)) (rows X) 1e-2)
    (check-within err (distance X (nmf-inverse-transform fit scores)) 1e-12)))

(test-case "small values fit as well as large ones"
  (define (relative-error scale)
    (define scaled
      (for/list ([row (in-list rank-two)])
        (map (lambda (x) (* scale x)) row)))
    (/ (nmf-result-reconstruction-err
        (nmf-fit (list*->host-matrix scaled) #:n-components 2 #:tol 0 #:max-iter 2000))
       scale))
  (for ([scale (in-list '(1e-100 1e-14 1e-10 1e10))])
    (check-within (relative-error scale) (relative-error 1) 1e-9)))

(test-case "there are as many components as columns, or as many as asked for"
  (define (count n-components)
    (define-values (fit scores) (nmf-fit-transform (noise 20 4) #:n-components n-components))
    (check-equal? (host-matrix-rows (nmf-result-components fit)) (host-matrix-cols scores))
    (host-matrix-cols scores))
  (check-equal? (map count '(#f 1 6)) '(4 1 6)))

(test-case "more iterations never fit worse"
  (define Y (noise 60 12))
  (for ([loss (in-list '(frobenius kullback-leibler))])
    (define errors
      (for/list ([max-iter (in-list '(0 1 5 25 125))])
        (nmf-result-reconstruction-err
         (nmf-fit Y #:n-components 3 #:beta-loss loss #:tol 0 #:max-iter max-iter))))
    (check-true (apply > errors))))

(test-case "a larger tolerance stops sooner"
  (define Y (noise 60 12))
  (define (iterations tol)
    (nmf-result-n-iter (nmf-fit Y #:n-components 3 #:tol tol #:max-iter 2000)))
  (check-true (< (iterations 1e-2) (iterations 1e-5) 2000)))

(test-case "a fit goes on from the matrices of another"
  (define Y (noise 60 12))
  (define (fit max-iter init)
    (nmf-fit-transform Y #:n-components 3 #:init init #:tol 0 #:max-iter max-iter))
  (define-values (half half-scores) (fit 10 'random))
  (define start (list half-scores (nmf-result-components half)))
  (define before (map rows start))
  (define-values (rest rest-scores) (fit 10 start))
  (define-values (whole whole-scores) (fit 20 'random))
  (check-close (rows (nmf-result-components rest)) (rows (nmf-result-components whole)))
  (check-close (rows rest-scores) (rows whole-scores))
  (check-equal? (map rows start) before))

(test-case "a matrix of zeros is fitted by zeros"
  (define zeros (list*->host-matrix '((0 0) (0 0) (0 0))))
  (for ([loss (in-list '(frobenius kullback-leibler))])
    (check-within (nmf-result-reconstruction-err (nmf-fit zeros #:beta-loss loss)) 0.0 1e-6)))

(test-case "a seed repeats a fit and another seed gives another"
  (define Y (noise 60 12))
  (define (fit seed)
    (rows (nmf-result-components (nmf-fit Y #:n-components 3 #:random-state seed))))
  (check-equal? (fit 3) (fit 3))
  (check-not-equal? (fit 3) (fit 4)))

(test-case "fits side by side on any number of threads agree"
  (define Y (noise 2000 40))
  (check-threads-agree (lambda ()
                         (rows (nmf-result-components (nmf-fit Y #:n-components 4 #:max-iter 20))))))

(test-case "a parameter set stands for its keywords"
  (define params (nmf-params #:n-components 1 #:max-iter 3))
  (define (shape-of fit)
    (list (host-matrix-rows (nmf-result-components fit)) (nmf-result-n-iter fit)))
  (check-equal? (shape-of (nmf-fit X #:params params #:tol 0)) '(1 3))
  (check-equal? (shape-of (nmf-fit X #:params params #:tol 0 #:n-components 2)) '(2 3)))

(test-case "a refused call names its argument"
  (define-values (fit scores) (nmf-fit-transform X #:n-components 2))
  (define components (nmf-result-components fit))
  (define negative (list*->host-matrix '((1 2) (3 -4))))
  (check-refusals
   ["nmf-fit: X: expected a host-matrix, got 5" (nmf-fit 5)]
   ["nmf-fit: X: expected no negative values, got -4 at row 1, column 1" (nmf-fit negative)]
   ["nmf-fit: X: expected finite values, got +nan.0 at row 0, column 1"
    (nmf-fit (list*->host-matrix '((1 +nan.0) (2 3))))]
   ["nmf-fit: n-components: expected an exact integer from 1 to 5, got 6"
    (nmf-fit X #:n-components 6)]
   ["nmf-fit: init: expected random, or a list of scores and components, got 'nndsvd"
    (nmf-fit X #:init 'nndsvd)]
   ["nmf-fit: init: scores: expected 5×2, got 2×3"
    (nmf-fit X #:init (list components scores) #:n-components 2)]
   ["nmf-fit: init: components: expected 2×3, got 5×2"
    (nmf-fit X #:init (list scores scores) #:n-components 2)]
   ["nmf-fit: init: components: expected no negative values, got -1 at row 0, column 2"
    (nmf-fit X #:init (list scores (list*->host-matrix '((1 1 -1) (1 1 1)))))]
   ["nmf-fit: solver: expected one of als, mu, got 'cd" (nmf-fit X #:solver 'cd)]
   ["nmf-fit: beta-loss: the solver als has only frobenius, got kullback-leibler"
    (nmf-fit X #:solver 'als #:beta-loss 'kullback-leibler)]
   ["nmf-fit: max-iter: expected an exact integer of at least 0, got -1" (nmf-fit X #:max-iter -1)]
   ["nmf-fit-transform: random-state: expected an exact integer of at least 0, got #f"
    (nmf-fit-transform X #:random-state #f)]
   ["nmf-inverse-transform: result: expected a nmf-result, got 5" (nmf-inverse-transform 5 scores)]
   ["nmf-inverse-transform: X: expected 2 columns, got 3" (nmf-inverse-transform fit X)]))
