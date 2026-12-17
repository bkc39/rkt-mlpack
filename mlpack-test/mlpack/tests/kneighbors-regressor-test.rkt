#lang racket/base

(require mlpack/core
         mlpack/neighbors
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define line (list*->host-matrix '((0) (1) (3) (7))))
(define targets (list->host-vector '(10.0 20.0 -5.0 1.0)))

(define (predictions query #:n-neighbors [k 2] #:weights [weights 'uniform])
  (host-vector->list (kneighbors-regressor-predict
                      (kneighbors-regressor-fit line targets #:n-neighbors k #:weights weights)
                      (and query (list*->host-matrix query)))))

(test-case "a prediction is the average of the neighbours' targets"
  (check-equal? (predictions '((0.4) (2.5) (9))) '(15.0 7.5 -2.0))
  (check-equal? (predictions '((5) (-100)) #:n-neighbors 4) '(6.5 6.5)))

(test-case "nearer rows can weigh more"
  (check-close (predictions '((0.25) (2.5)) #:weights 'distance) '(12.5 1.25))
  (check-equal? (predictions '((1) (7)) #:n-neighbors 4 #:weights 'distance) '(20.0 1.0)))

(test-case "without a matrix, each fitted row is predicted from the others"
  (check-equal? (predictions #f #:n-neighbors 1) '(20.0 10.0 20.0 -5.0)))

(test-case "exact integers are targets too"
  (define fitted (kneighbors-regressor-fit line (list->host-vector '(1 2 4 8)) #:n-neighbors 2))
  (define found (kneighbors-regressor-predict fitted line))
  (check-equal? (host-vector->list found) '(1.5 1.5 3.0 6.0)))

(test-case "averages of the largest targets are finite"
  (define huge (list->host-vector '(1.7e308 1.7e308 1.7e308 -1.7e308)))
  (define (predict k weights)
    (host-vector->list (kneighbors-regressor-predict
                        (kneighbors-regressor-fit line huge #:n-neighbors k #:weights weights)
                        (list*->host-matrix '((0.5))))))
  (check-close (predict 3 'uniform) '(1.7e308))
  (check-close (predict 4 'uniform) '(0.85e308))
  (check-close (predict 3 'distance) '(1.7e308)))

(test-case "a matrix of targets is averaged by column"
  (define X (noise 400 3))
  (define Y (noise 400 2))
  (define queries (noise 30 3 #:seed 2))
  (define (column j)
    (list->host-vector (for/list ([i (in-range 400)])
                         (host-matrix-ref Y i j))))
  (for ([weights (in-list '(uniform distance))])
    (define (predict y)
      (kneighbors-regressor-predict (kneighbors-regressor-fit X y #:weights weights) queries))
    (check-equal?
     (host-matrix->list* (predict Y))
     (map list (host-vector->list (predict (column 0))) (host-vector->list (predict (column 1)))))))

(test-case "a model keeps its size"
  (define fitted (kneighbors-regressor-fit (noise 6 3) (noise 6 1)))
  (check-true (kneighbors-regressor-result? fitted))
  (check-equal? (kneighbors-regressor-result-n-samples-fit fitted) 6)
  (check-equal? (kneighbors-regressor-result-n-features-in fitted) 3)
  (check-equal? (host-matrix-cols (kneighbors-regressor-predict fitted)) 1))

(test-case "a model answers side by side predictions on any number of threads"
  (define fitted (kneighbors-regressor-fit (noise 3000 3) (noise 3000 2) #:weights 'distance))
  (check-threads-agree
   (lambda () (host-matrix->list* (kneighbors-regressor-predict fitted (noise 1000 3 #:seed 2))))))

(test-case "a parameter set stands for its keywords"
  (define params
    (kneighbors-regressor-params #:n-neighbors 2 #:weights 'distance #:metric 'chebyshev))
  (define fitted (kneighbors-regressor-fit line targets #:params params))
  (check-equal? (host-vector->list (kneighbors-regressor-predict fitted))
                (predictions #f #:weights 'distance)))

(test-case "refusals name their argument"
  (define fitted (kneighbors-regressor-fit line targets #:n-neighbors 4))
  (check-refusals
   ["kneighbors-regressor-fit: X: expected a host-matrix, got 5" (kneighbors-regressor-fit 5 targets)]
   ["kneighbors-regressor-fit: y: expected a host-vector or a host-matrix, got '(1 2 3 4)"
    (kneighbors-regressor-fit line '(1 2 3 4))]
   ["kneighbors-regressor-fit: y: expected 4 rows, got 2"
    (kneighbors-regressor-fit line (list->host-vector '(1 2)))]
   ["kneighbors-regressor-fit: y: expected 4 rows, got 2" (kneighbors-regressor-fit line (noise 2 4))]
   ["kneighbors-regressor-fit: y: expected finite values, got +nan.0 at row 2, column 0"
    (kneighbors-regressor-fit line (list->host-vector '(1.0 2.0 +nan.0 0.0)))]
   ["kneighbors-regressor-fit: y: expected finite values, got -inf.0 at row 1, column 2"
    (kneighbors-regressor-fit line (list*->host-matrix '((1 2 3) (4 5 -inf.0) (1 2 3) (4 5 6))))]
   ["kneighbors-regressor-fit: n-neighbors: expected at most 4, the fitted rows, got 5"
    (kneighbors-regressor-fit line targets)]
   ["kneighbors-regressor-fit: weights: expected one of distance, uniform, got #f"
    (kneighbors-regressor-fit line targets #:n-neighbors 1 #:weights #f)]
   ["kneighbors-regressor-predict: result: expected a kneighbors-regressor-result, got 5"
    (kneighbors-regressor-predict 5 line)]
   ["kneighbors-regressor-predict: n-neighbors: expected at most 3, the other fitted rows, got 4"
    (kneighbors-regressor-predict fitted)]))
