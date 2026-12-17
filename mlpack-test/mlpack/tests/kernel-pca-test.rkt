#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/list split-at)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define X (noise 40 3))

(define rows host-matrix->list*)
(define vector-of host-vector->list)

(define (column matrix i)
  (for/list ([row (in-range (host-matrix-rows matrix))])
    (host-matrix-ref matrix row i)))

(define (same-up-to-sign xs ys)
  (define against (for/sum ([x (in-list xs)] [y (in-list ys)]) (* x y)))
  (check-close (map (if (< against 0) - values) xs) ys))

(test-case "the linear kernel gives the principal components' scores"
  (define-values (fit scores) (kernel-pca-fit-transform X))
  (define-values (pca pca-scores) (pca-fit-transform X))
  (check-close (map sqrt (vector-of (kernel-pca-result-eigenvalues fit)))
               (vector-of (pca-result-singular-values pca)))
  (for ([i (in-range 3)])
    (same-up-to-sign (column scores i) (column pca-scores i))))

(test-case "one circle inside another comes apart on the first component"
  (define circles
    (for*/list ([radius (in-list '(1 5))]
                [step (in-range 12)])
      (define angle (* step (/ (asin 1) 3)))
      (list (* radius (cos angle)) (* radius (sin angle)))))
  (define-values (_ scores)
    (kernel-pca-fit-transform (list*->host-matrix circles) #:n-components 1 #:kernel 'rbf))
  (define-values (inner outer) (split-at (column scores 0) 12))
  (check-true (or (< (apply max inner) (apply min outer)) (< (apply max outer) (apply min inner)))))

(test-case "the eigenvalues are the scores' squared lengths, in decreasing order"
  (for ([kernel (in-list '(linear poly rbf sigmoid cosine))])
    (define-values (fit scores) (kernel-pca-fit-transform X #:kernel kernel))
    (match-define (kernel-pca-result eigenvalues eigenvectors) fit)
    (define lengths (vector-of eigenvalues))
    (check-true (and (apply > lengths) (andmap positive? lengths)))
    (for ([eigenvalue (in-list lengths)]
          [i (in-naturals)])
      (define scale (sqrt eigenvalue))
      (check-within (for/sum ([x (in-list (column scores i))]) (* x x)) eigenvalue 1e-9)
      (check-close (for/list ([x (in-list (column eigenvectors i))])
                     (* scale x))
                   (column scores i)
                   1e-7))))

(test-case "components past those that vary have scores of 0"
  (define-values (fit scores) (kernel-pca-fit-transform X #:n-components 5))
  (check-equal? (map positive? (vector-of (kernel-pca-result-eigenvalues fit))) '(#t #t #t #f #f))
  (check-equal? (map zero? (column scores 3)) (map (lambda (_) #t) (column scores 3)))
  (check-equal? (host-matrix-cols (kernel-pca-result-eigenvectors fit)) 5))

(test-case "fewer components are the first of them all"
  (define-values (_ all) (kernel-pca-fit-transform X #:kernel 'rbf))
  (define-values (fit scores) (kernel-pca-fit-transform X #:kernel 'rbf #:n-components 2))
  (check-equal? (host-vector-length (kernel-pca-result-eigenvalues fit)) 2)
  (for ([i (in-range 2)])
    (check-close (column scores i) (column all i))))

(test-case "fits side by side on any number of threads agree"
  (define Y (noise 300 5))
  (check-threads-agree (lambda ()
                         (define-values (_ scores)
                           (kernel-pca-fit-transform Y #:kernel 'rbf #:n-components 3))
                         (rows scores))))

(test-case "tied components span the same space on any number of threads"
  (define circle
    (for/list ([step (in-range 200)])
      (define angle (* step (/ (asin 1) 50)))
      (list (cos angle) (sin angle))))
  (define (products threads)
    (parameterize ([current-thread-count threads])
      (define-values (_ scores)
        (kernel-pca-fit-transform (list*->host-matrix circle) #:kernel 'rbf #:n-components 4))
      (match-define (cons first-row _) (rows scores))
      (for/list ([row (in-list (rows scores))])
        (for/sum ([x (in-list first-row)] [y (in-list row)]) (* x y)))))
  (for ([threads (in-list '(2 3 4))])
    (check-close (products threads) (products 1))))

(test-case "a parameter set stands for its keywords"
  (define params (kernel-pca-params #:n-components 1 #:kernel 'rbf))
  (define (count-of fit)
    (host-vector-length (kernel-pca-result-eigenvalues fit)))
  (check-equal? (count-of (kernel-pca-fit X #:params params)) 1)
  (check-equal? (count-of (kernel-pca-fit X #:params params #:n-components 4)) 4))

(test-case "a refused call names its argument"
  (define wide (list*->host-matrix '((1e150 1e150) (1e150 -1e150) (1 1) (2 0))))
  (check-refusals
   ["kernel-pca-fit: X: expected a host-matrix, got 5" (kernel-pca-fit 5)]
   ["kernel-pca-fit: X: every row is the same" (kernel-pca-fit (list*->host-matrix '((1 2) (1 2))))]
   ["kernel-pca-fit: X: the values are too large for this kernel"
    (kernel-pca-fit X #:kernel 'poly #:degree 5000)]
   ["kernel-pca-fit: X: the values are too large for this kernel"
    (kernel-pca-fit wide #:kernel 'sigmoid #:gamma 1e10)]
   ["kernel-pca-fit: n-components: expected an exact integer from 1 to 40, got 41"
    (kernel-pca-fit X #:n-components 41)]
   ["kernel-pca-fit: kernel: expected one of cosine, linear, poly, rbf, sigmoid, got 'laplacian"
    (kernel-pca-fit X #:kernel 'laplacian)]
   ["kernel-pca-fit: gamma: expected a finite real of more than 0, got 0"
    (kernel-pca-fit X #:gamma 0)]
   ["kernel-pca-fit: degree: expected an exact integer of at least 1, got 2.5"
    (kernel-pca-fit X #:degree 2.5)]
   ["kernel-pca-fit-transform: coef0: expected a finite real, got +inf.0"
    (kernel-pca-fit-transform X #:coef0 +inf.0)]))
