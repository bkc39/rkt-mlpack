#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/flonum for/flvector)
         (only-in racket/match match-define)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define)

(define squares (list*->host-matrix '((0 0) (0 2) (2 0) (2 2) (10 10) (10 12) (12 10) (12 12))))

(define (noise rows cols)
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed 1)
    (flvector->host-matrix
     (for/flvector #:length (* rows cols) ([_ (in-range (* rows cols))]) (random))
     rows
     cols)))

(define (values-of fit)
  (match-define (kmeans-result centroids labels inertia n-iter) fit)
  (list (host-matrix->list* centroids) (host-vector->list labels) inertia n-iter))

(define algorithms '(lloyd elkan pelleg-moore))

(test-case "two squares are two clusters"
  (for ([algorithm (in-list algorithms)])
    (match-define (list centroids labels inertia n-iter)
      (values-of
       (kmeans-fit squares #:init (list*->host-matrix '((0 0) (12 12))) #:algorithm algorithm)))
    (check-equal? centroids '((1.0 1.0) (11.0 11.0)))
    (check-equal? labels '(0 0 0 0 1 1 1 1))
    (check-equal? inertia 16.0)
    (check-equal? n-iter 2)))

(test-case "a fit does not change its arguments"
  (define rows (host-matrix->list* squares))
  (define init (list*->host-matrix '((0 0) (12 12))))
  (kmeans-fit squares #:init init)
  (check-equal? (host-matrix->list* init) '((0.0 0.0) (12.0 12.0)))
  (check-equal? (host-matrix->list* squares) rows))

(test-case "one seed gives one result, also from fits side by side"
  (define X (noise 50000 10))
  (define (fit seed)
    (values-of (kmeans-fit X #:init 'random #:n-init 2 #:max-iter 20 #:random-state seed)))
  (define first-fit (fit 3))
  (define fits
    (for/list ([threads (in-list '(1 2 3 4))])
      (thread #:keep 'results
              (lambda ()
                (parameterize ([current-thread-count threads])
                  (fit 3))))))
  (for ([result (in-list (map thread-wait fits))])
    (check-equal? result first-fit))
  (check-not-equal? (fit 4) first-fit)
  (check-equal? (values-of (kmeans-fit squares)) (values-of (kmeans-fit squares #:random-state 0))))

(test-case "predicting the training rows returns their labels and inertia"
  (define X (noise 2000 5))
  (for ([algorithm (in-list algorithms)])
    (match-define (kmeans-result centroids labels inertia _) (kmeans-fit X #:algorithm algorithm))
    (check-equal? (host-vector->list (kmeans-predict centroids X)) (host-vector->list labels))
    (check-equal? (kmeans-score centroids X) (- inertia))
    (define distances (host-matrix->list* (kmeans-transform centroids X)))
    (check-within (for/sum ([row (in-list distances)]) (expt (apply min row) 2))
                  inertia
                  (* 1e-9 inertia))))

(test-case "n-init auto is 10 for random starts and 1 for k-means++"
  (define X (noise 500 3))
  (for ([init (in-list '(random k-means++))]
        [runs (in-list '(10 1))])
    (check-equal? (values-of (kmeans-fit X #:init init))
                  (values-of (kmeans-fit X #:init init #:n-init runs))))
  (define (inertia runs)
    (kmeans-result-inertia (kmeans-fit X #:init 'random #:n-init runs #:random-state 1)))
  (check-true (< (inertia 'auto) (inertia 1))))

(test-case "a parameter set stands for its keywords"
  (define X (noise 500 3))
  (define params (kmeans-params #:n-clusters 4 #:init 'random))
  (check-equal? (values-of (kmeans-fit X #:params params))
                (values-of (kmeans-fit X #:n-clusters 4 #:init 'random)))
  (check-equal? (values-of (kmeans-fit X #:params params #:n-clusters 5))
                (values-of (kmeans-fit X #:n-clusters 5 #:init 'random))))

(test-case "max-iter bounds the iterations"
  (check-equal? (kmeans-result-n-iter (kmeans-fit (noise 2000 5) #:max-iter 3 #:tol 0)) 3))

(test-case "other threads run during a fit"
  (define X (noise 100000 20))
  (define longest 0)
  (define ticker
    (thread (lambda ()
              (let loop ([before (current-inexact-milliseconds)])
                (sleep 0.005)
                (define now (current-inexact-milliseconds))
                (set! longest (max longest (- now before)))
                (loop now)))))
  (define start (current-inexact-milliseconds))
  (kmeans-fit X #:n-clusters 50 #:tol 0 #:max-iter 60)
  (define fit-time (- (current-inexact-milliseconds) start))
  (kill-thread ticker)
  (check-true (< longest (/ fit-time 3)) (format "~a ms of ~a ms" longest fit-time)))

(define (refused message thunk)
  (check-exn (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) message))) thunk message))

(define-syntax-parse-rule (check-refusals [message:expr call:expr] ...)
  (begin
    (refused message (lambda () call)) ...))

(test-case "a refused fit names its argument, and Racket goes on"
  (check-refusals
   ["kmeans-fit: X: expected a host-matrix, got 5" (kmeans-fit 5)]
   ["kmeans-fit: X: expected finite values, got +nan.0 at row 1, column 0"
    (kmeans-fit (list*->host-matrix '((1) (+nan.0))) #:n-clusters 1)]
   ["kmeans-fit: X: the values are too large for their squared distances"
    (kmeans-fit (list*->host-matrix '((1) (1e200))) #:n-clusters 1)]
   ["kmeans-fit: n-clusters: expected an exact integer from 1 to 8, got 9"
    (kmeans-fit squares #:n-clusters 9)]
   ["kmeans-fit: n-clusters: expected an exact integer from 1 to 8, got 0"
    (kmeans-fit squares #:n-clusters 0)]
   ["kmeans-fit: n-clusters: expected 1, the rows of init, got 2"
    (kmeans-fit squares #:n-clusters 2 #:init (list*->host-matrix '((0 0))))]
   ["kmeans-fit: n-clusters: expected 1, the rows of init, got 8"
    (kmeans-fit squares #:params (kmeans-params) #:init (list*->host-matrix '((0 0))))]
   ["kmeans-fit: init: the values are too large for their squared distances"
    (kmeans-fit squares #:init (list*->host-matrix '((0 1e200))))]
   ["kmeans-fit: init: expected the 2 columns of X, got 1"
    (kmeans-fit squares #:init (list*->host-matrix '((0))))]
   ["kmeans-fit: init: expected finite values, got +inf.0 at row 0, column 1"
    (kmeans-fit squares #:init (list*->host-matrix '((0 +inf.0))))]
   ["kmeans-fit: init: expected one of k-means++, random, got 'farthest"
    (kmeans-fit squares #:init 'farthest)]
   ["kmeans-fit: n-init: expected an exact integer of at least 1, got 0"
    (kmeans-fit squares #:n-init 0)]
   ["kmeans-fit: max-iter: expected an exact integer of at least 1, got 2.0"
    (kmeans-fit squares #:max-iter 2.0)]
   ["kmeans-fit: tol: expected a finite real of at least 0, got -1" (kmeans-fit squares #:tol -1)]
   ["kmeans-fit: tol: expected a finite real of at least 0, got +nan.0"
    (kmeans-fit squares #:tol +nan.0)]
   ["kmeans-fit: algorithm: expected one of elkan, lloyd, pelleg-moore, got 'auto"
    (kmeans-fit squares #:algorithm 'auto)]
   ["kmeans-fit: random-state: expected an exact integer of at least 0, got -1"
    (kmeans-fit squares #:random-state -1)]
   ["kmeans-predict: X: expected the 1 columns of centroids, got 2"
    (kmeans-predict (list*->host-matrix '((0))) squares)]
   ["kmeans-score: centroids: expected a host-matrix, got 5" (kmeans-score 5 squares)]
   ["kmeans-score: centroids: the values are too large for their squared distances"
    (kmeans-score (list*->host-matrix '((-1e200 0))) squares)]
   ["kmeans-transform: centroids: expected finite values, got +nan.0 at row 0, column 0"
    (kmeans-transform (list*->host-matrix '((+nan.0 0))) squares)])
  (check-equal? (kmeans-result-inertia (kmeans-fit squares #:n-clusters 2)) 16.0))
