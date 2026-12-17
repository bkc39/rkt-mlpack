#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/list remove-duplicates)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise)
         (only-in "private/twin.rkt" check-close))

(define X (noise 60 3))

(define rows host-matrix->list*)

(define (products matrix)
  (define table (rows matrix))
  (for/list ([a (in-list table)])
    (for/list ([b (in-list table)])
      (for/sum ([x (in-list a)] [y (in-list b)]) (* x y)))))

(define (rbf-kernel gamma)
  (define table (rows X))
  (for/list ([a (in-list table)])
    (for/list ([b (in-list table)])
      (exp (- (* gamma (for/sum ([x (in-list a)] [y (in-list b)]) (expt (- x y) 2))))))))

(define (largest-error got want)
  (for*/fold ([largest 0.0])
             ([(gs ws) (in-parallel got want)]
              [(g w) (in-parallel gs ws)])
    (max largest (abs (- g w)))))

(test-case "from every row, the features' products are the kernel"
  (for ([selection (in-list '(random k-means))])
    (define-values (_ features)
      (nystroem-fit-transform X #:n-components 60 #:gamma 2 #:selection selection))
    (check-true (< (largest-error (products features) (rbf-kernel 2)) 1e-6))))

(test-case "more components come closer to the kernel"
  (define kernel (rbf-kernel 2))
  (define errors
    (for/list ([n-components (in-list '(2 10 60))])
      (define-values (_ features) (nystroem-fit-transform X #:n-components n-components #:gamma 2))
      (largest-error (products features) kernel)))
  (check-true (apply > errors)))

(test-case "the principal components of the features are the kernel's"
  (define-values (_ features) (nystroem-fit-transform X #:gamma 2))
  (check-close (for/list ([x (in-list (host-vector->list (pca-result-singular-values
                                                          (pca-fit features #:n-components 5))))])
                 (* x x))
               (host-vector->list (kernel-pca-result-eigenvalues
                                   (kernel-pca-fit X #:kernel 'rbf #:gamma 2 #:n-components 5)))
               1e-6))

(test-case "new rows get the features that they had in the fit, even from 20 components of rank 3"
  (define seventh (list*->host-matrix (list (list-ref (rows X) 7))))
  (for ([kernel (in-list '(linear poly rbf sigmoid cosine))])
    (define-values (fit features) (nystroem-fit-transform X #:n-components 20 #:kernel kernel))
    (parameterize ([current-thread-count 3])
      (check-equal? (rows (nystroem-transform fit X)) (rows features)))
    ;; The components' kernel can be singular, so the square root of the rounding
    ;; stays. It depends on the processor.
    (check-close (rows (nystroem-transform fit seventh)) (list (list-ref (rows features) 7)) 1e-6)))

(test-case "the components are different rows, or every row when there are fewer"
  (define table (rows X))
  (define (components n-components)
    (rows (nystroem-result-components (nystroem-fit X #:n-components n-components))))
  (define some (components 30))
  (check-equal? (length (remove-duplicates some)) 30)
  (for ([row (in-list some)])
    (check-not-false (member row table)))
  (check-equal? (sort (components 100) < #:key car) (sort table < #:key car)))

(test-case "a seed repeats a fit and another seed gives another"
  (define (fit seed)
    (rows (nystroem-result-components (nystroem-fit X #:n-components 5 #:random-state seed))))
  (check-equal? (fit 3) (fit 3))
  (check-not-equal? (fit 3) (fit 4)))

(test-case "k-means picks the same centres on any number of threads"
  (define Y (noise 20000 8))
  (define (centres threads)
    (parameterize ([current-thread-count threads])
      (rows (nystroem-result-components (nystroem-fit Y #:n-components 20 #:selection 'k-means)))))
  (define alone (centres 1))
  (for ([threads (in-list '(1 2 3 4 4 4))])
    (check-equal? (centres threads) alone)))

(test-case "a fit keeps its kernel"
  (define fit (nystroem-fit X #:kernel 'poly #:degree 2 #:coef0 0))
  (check-equal? (nystroem-result-kernel fit) 'poly)
  (check-equal? (nystroem-result-gamma fit) (/ 1.0 3))
  (check-equal? (nystroem-result-degree fit) 2)
  (check-equal? (nystroem-result-coef0 fit) 0))

(test-case "a parameter set stands for its keywords"
  (define params (nystroem-params #:n-components 4 #:kernel 'cosine))
  (define (shape-of fit)
    (list (host-matrix-rows (nystroem-result-components fit)) (nystroem-result-kernel fit)))
  (check-equal? (shape-of (nystroem-fit X #:params params)) '(4 cosine))
  (check-equal? (shape-of (nystroem-fit X #:params params #:n-components 2)) '(2 cosine)))

(test-case "a refused call names its argument"
  (define fit (nystroem-fit X))
  (check-refusals
   ["nystroem-fit: X: expected a host-matrix, got 5" (nystroem-fit 5)]
   ["nystroem-fit: n-components: expected an exact integer of at least 1, got 0"
    (nystroem-fit X #:n-components 0)]
   ["nystroem-fit: kernel: expected one of cosine, linear, poly, rbf, sigmoid, got 'laplacian"
    (nystroem-fit X #:kernel 'laplacian)]
   ["nystroem-fit: selection: expected one of k-means, random, got 'ordered"
    (nystroem-fit X #:selection 'ordered)]
   ["nystroem-fit-transform: random-state: expected an exact integer of at least 0, got #f"
    (nystroem-fit-transform X #:random-state #f)]
   ["nystroem-transform: result: expected a nystroem-result, got 5" (nystroem-transform 5 X)]
   ["nystroem-transform: X: expected 3 columns, got 1"
    (nystroem-transform fit (list*->host-matrix '((1))))]
   ["nystroem-transform: X: expected finite values, got +nan.0 at row 0, column 2"
    (nystroem-transform fit (list*->host-matrix '((1 2 +nan.0))))]))
