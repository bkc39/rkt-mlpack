#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/list append* make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise))

(define line (list*->host-matrix '((0) (1) (2) (4) (6) (7) (8) (20))))

(define (values-of fit)
  (match-define (dbscan-result labels core) fit)
  (list (host-vector->list labels) (host-vector->list core)))

(test-case "two clusters share a border sample, which joins the first"
  (check-equal? (values-of (dbscan-fit line #:eps 2 #:min-samples 4)) '((0 0 0 0 1 1 1 -1) (2 4))))

(test-case "every sample can be noise or core"
  (check-equal? (values-of (dbscan-fit line)) (list (make-list 8 -1) '()))
  (check-equal? (values-of (dbscan-fit line #:min-samples 1)) '((0 1 2 3 4 5 6 7) (0 1 2 3 4 5 6 7)))
  (check-equal? (values-of (dbscan-fit line #:eps 1e300 #:min-samples 8))
                (list (make-list 8 0) '(0 1 2 3 4 5 6 7))))

(test-case "a weight counts as that many copies of the row"
  (define rows (host-matrix->list* (noise 300 2)))
  (define weights
    (for/list ([i (in-range 300)])
      (add1 (modulo i 3))))
  (define copied (append* (map make-list weights rows)))
  (define (fit X [weight #f])
    (dbscan-fit (list*->host-matrix X) #:eps 0.05 #:min-samples 6 #:sample-weight weight))
  (match-define (list labels core) (values-of (fit rows (list->host-vector weights))))
  (match-define (list copied-labels _) (values-of (fit copied)))
  (check-equal? (append* (map make-list weights labels)) copied-labels)
  (check-true (< 10 (length core) 290))
  (check-equal? (values-of (fit rows
                                (list->host-vector (map exact->inexact weights) #:dtype 'float64)))
                (list labels core)))

(test-case "fits side by side on any number of threads agree"
  (define X (noise 50000 3))
  (define (fit threads)
    (parameterize ([current-thread-count threads])
      (values-of (dbscan-fit X #:eps 0.03 #:min-samples 8))))
  (define fits
    (for/list ([threads (in-list '(1 2 3 4))])
      (thread #:keep 'results (lambda () (fit threads)))))
  (define alone (fit 1))
  (match-define (list labels _) alone)
  (check-true (< 1 (apply max labels)))
  (for ([result (in-list (map thread-wait fits))])
    (check-equal? result alone)))

(test-case "a parameter set stands for its keywords"
  (define params (dbscan-params #:eps 2 #:min-samples 4))
  (check-equal? (values-of (dbscan-fit line #:params params))
                (values-of (dbscan-fit line #:eps 2 #:min-samples 4)))
  (check-equal? (values-of (dbscan-fit line #:params params #:min-samples 3))
                (values-of (dbscan-fit line #:eps 2 #:min-samples 3))))

(test-case "a refused fit names its argument"
  (check-refusals
   ["dbscan-fit: X: expected a host-matrix, got 5" (dbscan-fit 5)]
   ["dbscan-fit: X: expected finite values, got +nan.0 at row 1, column 0"
    (dbscan-fit (list*->host-matrix '((1) (+nan.0))))]
   ["dbscan-fit: eps: expected a finite real of more than 0, got 0" (dbscan-fit line #:eps 0)]
   ["dbscan-fit: eps: expected a finite real of more than 0, got +inf.0"
    (dbscan-fit line #:eps +inf.0)]
   ["dbscan-fit: eps: expected a finite real of more than 0, got +nan.0"
    (dbscan-fit line #:eps +nan.0)]
   ["dbscan-fit: eps: the value is too small for its square" (dbscan-fit line #:eps 1e-171)]
   ["dbscan-fit: min-samples: expected an exact integer of at least 1, got 0"
    (dbscan-fit line #:min-samples 0)]
   ["dbscan-fit: sample-weight: expected a host-vector, got '(1)"
    (dbscan-fit line #:sample-weight '(1))]
   ["dbscan-fit: sample-weight: expected 8 elements, got 1"
    (dbscan-fit line #:sample-weight (list->host-vector '(1)))]
   ["dbscan-fit: sample-weight: expected finite values, got +nan.0 at row 1, column 0"
    (dbscan-fit line #:sample-weight (list->host-vector '(1 +nan.0 1 1 1 1 1 1)))]))
