#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/list range remove-duplicates)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise))

(define line (list*->host-matrix '((0) (1) (3) (7) (15))))

(define (values-of fit)
  (match-define (single-linkage-result labels children distances) fit)
  (list (host-vector->list labels) (host-matrix->list* children) (host-vector->list distances)))

(define (labels-of fit)
  (host-vector->list (single-linkage-result-labels fit)))

(test-case "the closest clusters merge first"
  (define merges '((0 1) (2 5) (3 6) (4 7)))
  (check-equal? (values-of (single-linkage-fit line)) `((0 0 0 0 1) ,merges (1.0 2.0 4.0 8.0)))
  (check-equal? (values-of (single-linkage-fit line #:n-clusters 5))
                `((4 3 2 1 0) ,merges (1.0 2.0 4.0 8.0)))
  (check-equal? (labels-of (single-linkage-fit line #:n-clusters 1)) '(0 0 0 0 0)))

(test-case "a threshold cuts below it"
  (define (cut threshold)
    (labels-of (single-linkage-fit line #:distance-threshold threshold)))
  (check-equal? (cut 4) (labels-of (single-linkage-fit line #:n-clusters 3)))
  (check-equal? (cut 4.5) (labels-of (single-linkage-fit line #:n-clusters 2)))
  (check-equal? (cut 0) '(4 3 2 1 0))
  (check-equal? (cut 100) '(0 0 0 0 0)))

(test-case "the number of clusters does not change the merges"
  (define X (noise 2000 3))
  (match-define (list _ children distances) (values-of (single-linkage-fit X)))
  (for ([k (in-list '(1 7 2000))])
    (match-define (list labels same-children same-distances)
      (values-of (single-linkage-fit X #:n-clusters k)))
    (check-equal? (list same-children same-distances) (list children distances))
    (check-equal? (sort (remove-duplicates labels) <) (range k))))

(test-case "a parameter set stands for its keywords"
  (define params (single-linkage-params #:distance-threshold 4))
  (check-false (hash-ref params 'n-clusters))
  (check-equal? (values-of (single-linkage-fit line #:params params))
                (values-of (single-linkage-fit line #:distance-threshold 4)))
  (check-equal?
   (values-of (single-linkage-fit line #:params params #:distance-threshold #f #:n-clusters 2))
   (values-of (single-linkage-fit line))))

(test-case "the merges are an int64 matrix"
  (define children (single-linkage-result-children (single-linkage-fit line)))
  (check-equal? (host-matrix-dtype children) 'int64)
  (check-equal? (host-matrix-dtype line) 'float64)
  (check-equal? (host-matrix-ref children 1 1) 5)
  (check-equal? (format "~a" children)
                "#<host-matrix int64[4×2]\n [[0 1]\n  [2 5]\n  [3 6]\n  [4 7]]>")
  (check-refusals
   ["host-matrix->flvector: expected a float64 matrix, got int64" (host-matrix->flvector children)]
   ["single-linkage-fit: X: expected a float64 matrix, got int64" (single-linkage-fit children)]
   ["kmeans-fit: init: expected a float64 matrix, got int64"
    (kmeans-fit (noise 10 2) #:init children)]))

(test-case "a refused fit names its argument"
  (check-refusals
   ["single-linkage-fit: X: expected a host-matrix, got 5" (single-linkage-fit 5)]
   ["single-linkage-fit: X: expected at least 2 rows, got 1"
    (single-linkage-fit (list*->host-matrix '((1))))]
   ["single-linkage-fit: X: expected finite values, got +inf.0 at row 1, column 0"
    (single-linkage-fit (list*->host-matrix '((1) (+inf.0))))]
   ["single-linkage-fit: n-clusters: expected an exact integer from 1 to 5, got 6"
    (single-linkage-fit line #:n-clusters 6)]
   ["single-linkage-fit: n-clusters: expected an exact integer from 1 to 5, got #f"
    (single-linkage-fit line #:n-clusters #f)]
   ["single-linkage-fit: n-clusters: expected #f beside a distance-threshold, got 2"
    (single-linkage-fit line #:n-clusters 2 #:distance-threshold 1)]
   ["single-linkage-fit: distance-threshold: expected a finite real of at least 0, got -1"
    (single-linkage-fit line #:distance-threshold -1)]))
