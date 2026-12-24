#lang racket/base

(require mlpack/core
         mlpack/neighbors
         (only-in racket/list argmin count take)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define corners (list*->host-matrix '((0 0) (3 0) (0 4) (6 8))))
(define query (list*->host-matrix '((6 4))))

(define (neighbors fitted [X #f] #:n-neighbors [k #f] #:by [search nearest-neighbors-kneighbors])
  (define-values (distances indices) (search fitted X #:n-neighbors k))
  (list (host-matrix->list* distances) (host-matrix->list* indices)))

(define (within fitted [X #f] #:radius [radius #f])
  (define-values (distances indices) (nearest-neighbors-radius-neighbors fitted X #:radius radius))
  (for/list ([found (in-list (list distances indices))])
    (map host-vector->list (vector->list found))))

(test-case "the nearest rows come first, by each distance"
  (define (from-query metric)
    (neighbors (nearest-neighbors-fit corners #:n-neighbors 4 #:metric metric) query))
  (check-equal? (from-query 'euclidean) `(((4.0 5.0 6.0 ,(sqrt 52.0))) ((3 1 2 0))))
  (check-equal? (from-query 'manhattan) '(((4.0 6.0 7.0 10.0)) ((3 2 1 0))))
  (match-define (list (list chebyshev) (list rows)) (from-query 'chebyshev))
  (check-equal? chebyshev '(4.0 4.0 6.0 6.0))
  (check-equal? (sort rows <) '(0 1 2 3)))

(test-case "the cosine distance ignores length"
  (define rays (list*->host-matrix '((2 0) (0 1e-200) (1e100 1e100) (-5 0))))
  (match-define (list (list distances) indices)
    (neighbors (nearest-neighbors-fit rays #:n-neighbors 4 #:metric 'cosine)
               (list*->host-matrix '((1 0)))))
  (check-equal? indices '((0 2 1 3)))
  (check-close distances (list 0 (- 1 (sqrt 1/2)) 1 2)))

(test-case "a fitted row leaves itself out, but not its equals"
  (define X (list*->host-matrix '((1 1) (1 1) (9 9) (1 2))))
  (match-define (list distances indices) (neighbors (nearest-neighbors-fit X) #:n-neighbors 1))
  (check-equal? distances `((0.0) (0.0) (,(sqrt 113.0)) (1.0)))
  (match-define (list (list a) (list b) (list c) (list d)) indices)
  (check-equal? (list a b c) '(1 0 3))
  (check-not-false (memv d '(0 1))))

(test-case "without a matrix, the fitted rows but each itself"
  (define X (noise 500 4))
  (for ([metric (in-list '(euclidean manhattan chebyshev cosine))])
    (define fitted (nearest-neighbors-fit X #:metric metric))
    (match-define (list distances indices) (neighbors fitted X #:n-neighbors 8))
    (check-equal? (map car indices) (build-list 500 values))
    (match-define (list others-distances others) (neighbors fitted #:n-neighbors 7))
    (check-equal? others (map cdr indices))
    (check-equal? others-distances (map cdr distances))))

(test-case "a neighbour of every row is found where there are many columns"
  (define X (noise 300 40))
  (define rows (host-matrix->list* X))
  (define (squared a b)
    (for/sum ([x (in-list a)] [y (in-list b)]) (expt (- x y) 2)))
  (match-define (list _ indices) (neighbors (nearest-neighbors-fit X) #:n-neighbors 1))
  (for ([row (in-list rows)]
        [found (in-list indices)]
        [i (in-naturals)])
    (define others
      (for/list ([j (in-range 300)]
                 #:unless (= i j))
        j))
    (check-equal? found (list (argmin (lambda (j) (squared row (list-ref rows j))) others)))))

(test-case "the furthest rows are the last of all neighbours"
  (define X (noise 300 3))
  (for ([metric (in-list '(euclidean manhattan chebyshev cosine))])
    (define fitted (nearest-neighbors-fit X #:metric metric))
    (match-define (list distances indices) (neighbors fitted #:n-neighbors 299))
    (check-equal? (neighbors fitted #:n-neighbors 4 #:by nearest-neighbors-kfurthest)
                  (for/list ([rows (in-list (list distances indices))])
                    (for/list ([row (in-list rows)])
                      (take (reverse row) 4))))))

(test-case "rows equal to the query are its furthest when there are no others"
  (define same (nearest-neighbors-fit (list*->host-matrix '((2 2) (2 2) (2 2) (2 5)))))
  (match-define (list distances indices)
    (neighbors same #:n-neighbors 3 #:by nearest-neighbors-kfurthest))
  (check-equal? distances '((3.0 0.0 0.0) (3.0 0.0 0.0) (3.0 0.0 0.0) (3.0 3.0 3.0)))
  (check-equal? (for/list ([row (in-list indices)])
                  (sort row <))
                '((1 2 3) (0 2 3) (0 1 3) (0 1 2))))

(test-case "every row within the radius is found, nearest first"
  (define fitted (nearest-neighbors-fit corners #:radius 5))
  (check-equal? (within fitted query) `(((4.0 5.0)) ((3 1))))
  (check-equal? (within fitted) '(((3.0 4.0) (3.0 5.0) (4.0 5.0) ()) ((1 2) (0 2) (0 1) ())))
  (check-equal? (within fitted corners #:radius 0) '(((0.0) (0.0) (0.0) (0.0)) ((0) (1) (2) (3)))))

(test-case "the rows within a radius are the first of all neighbours"
  (define X (noise 300 3))
  (define Q (noise 50 3 #:seed 2))
  (for ([metric (in-list '(euclidean manhattan chebyshev cosine))]
        [radius (in-list '(0.2 0.3 0.15 0.05))])
    (define fitted (nearest-neighbors-fit X #:metric metric))
    (match-define (list distances indices) (neighbors fitted Q #:n-neighbors 300))
    (define near
      (for/list ([row (in-list distances)])
        (count (lambda (distance) (<= distance radius)) row)))
    (check-true (< 0 (apply + near) (* 50 300)))
    (check-equal? (within fitted Q #:radius radius)
                  (list (map take distances near) (map take indices near)))))

(test-case "the nearest rows of a chain as deep as its rows are found"
  (define chain-rows 20860)
  (define columns 10)
  (define first-power -1070)
  (define query-every 997)
  (define row-at
    (for/vector ([r (in-range chain-rows)])
      (for/list ([column (in-range columns)])
        (if (= column (modulo r columns))
            (expt 2.0 (+ first-power (quotient r columns)))
            0.0))))
  (define rows (vector->list row-at))
  (define queries
    (for/list ([r (in-range 0 chain-rows query-every)])
      (vector-ref row-at r)))
  (define (manhattan a b)
    (for/sum ([x (in-list a)] [y (in-list b)]) (abs (- x y))))
  (define (distances-from point candidates)
    (map (lambda (candidate) (manhattan point candidate)) candidates))
  (match-define (list distances indices)
    (neighbors (nearest-neighbors-fit (list*->host-matrix rows) #:metric 'manhattan)
               (list*->host-matrix queries)
               #:n-neighbors 3))
  (check-equal? distances
                (for/list ([point (in-list queries)])
                  (take (sort (distances-from point rows) <) 3)))
  (check-equal? (for/list ([point (in-list queries)]
                           [found (in-list indices)])
                  (distances-from point (map (lambda (i) (vector-ref row-at i)) found)))
                distances))

(test-case "a model answers side by side searches on any number of threads"
  (define fitted (nearest-neighbors-fit (noise 5000 3)))
  (check-threads-agree (lambda () (apply append (neighbors fitted (noise 2000 3 #:seed 2)))))
  (check-threads-agree (lambda () (apply append (neighbors fitted))))
  (check-threads-agree (lambda () (apply append (within fitted #:radius 0.05)))))

(test-case "a model keeps its parameters and its size"
  (define fitted (nearest-neighbors-fit corners #:n-neighbors 3 #:metric 'manhattan))
  (check-true (nearest-neighbors-result? fitted))
  (check-equal? (nearest-neighbors-result-n-samples-fit fitted) 4)
  (check-equal? (nearest-neighbors-result-n-features-in fitted) 2)
  (define-values (distances indices) (nearest-neighbors-kneighbors fitted))
  (check-equal? (map host-matrix-cols (list distances indices)) '(3 3)))

(test-case "a parameter set stands for its keywords"
  (define params (nearest-neighbors-params #:n-neighbors 2 #:metric 'chebyshev))
  (check-equal? (neighbors (nearest-neighbors-fit corners #:params params))
                (neighbors (nearest-neighbors-fit corners #:n-neighbors 2 #:metric 'chebyshev))))

(test-case "refusals name their argument"
  (define fitted (nearest-neighbors-fit corners))
  (define cosine (nearest-neighbors-fit query #:metric 'cosine))
  (check-refusals
   ["nearest-neighbors-fit: X: expected a host-matrix, got 5" (nearest-neighbors-fit 5)]
   ["nearest-neighbors-fit: X: expected finite values, got +nan.0 at row 1, column 0"
    (nearest-neighbors-fit (list*->host-matrix '((1) (+nan.0))))]
   ["nearest-neighbors-fit: X: the values are too large for their distances"
    (nearest-neighbors-fit (list*->host-matrix '((1e200) (-1e200))))]
   ["nearest-neighbors-fit: n-neighbors: expected an exact integer of at least 1, got 0"
    (nearest-neighbors-fit corners #:n-neighbors 0)]
   ["nearest-neighbors-fit: metric: expected one of chebyshev, cosine, euclidean, manhattan, got 'l2"
    (nearest-neighbors-fit corners #:metric 'l2)]
   ["nearest-neighbors-fit: X: row 0 is all zeros, which has no cosine distance"
    (nearest-neighbors-fit corners #:metric 'cosine)]
   ["nearest-neighbors-fit: radius: expected a finite real of at least 0, got -1"
    (nearest-neighbors-fit corners #:radius -1)]
   ["nearest-neighbors-kneighbors: result: expected a nearest-neighbors-result, got 5"
    (nearest-neighbors-kneighbors 5)]
   ["nearest-neighbors-kneighbors: X: expected a host-matrix, got 5"
    (nearest-neighbors-kneighbors fitted 5)]
   ["nearest-neighbors-kneighbors: X: expected 2 columns, got 1"
    (nearest-neighbors-kneighbors fitted (list*->host-matrix '((1))))]
   ["nearest-neighbors-kneighbors: X: expected finite values, got -inf.0 at row 0, column 1"
    (nearest-neighbors-kneighbors fitted (list*->host-matrix '((1 -inf.0))) #:n-neighbors 1)]
   ["nearest-neighbors-kneighbors: X: row 0 is all zeros, which has no cosine distance"
    (nearest-neighbors-kneighbors cosine (list*->host-matrix '((0 0))) #:n-neighbors 1)]
   ["nearest-neighbors-kneighbors: n-neighbors: expected an exact integer of at least 1, got 1.0"
    (nearest-neighbors-kneighbors fitted #:n-neighbors 1.0)]
   ["nearest-neighbors-kneighbors: n-neighbors: expected at most 4, the fitted rows, got 5"
    (nearest-neighbors-kneighbors fitted query)]
   ["nearest-neighbors-kneighbors: n-neighbors: expected at most 3, the other fitted rows, got 4"
    (nearest-neighbors-kneighbors fitted #:n-neighbors 4)]
   ["nearest-neighbors-kfurthest: n-neighbors: expected at most 4, the fitted rows, got 5"
    (nearest-neighbors-kfurthest fitted query)]
   ["nearest-neighbors-radius-neighbors: result: expected a nearest-neighbors-result, got 5"
    (nearest-neighbors-radius-neighbors 5)]
   ["nearest-neighbors-radius-neighbors: X: expected 2 columns, got 1"
    (nearest-neighbors-radius-neighbors fitted (list*->host-matrix '((1))))]
   ["nearest-neighbors-radius-neighbors: radius: expected a finite real of at least 0, got +inf.0"
    (nearest-neighbors-radius-neighbors fitted #:radius +inf.0)]))
