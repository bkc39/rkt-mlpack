#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals noise))

(define line (list*->host-matrix '((0) (1) (2) (10) (11) (12) (13) (30))))

(define (values-of fit)
  (match-define (mean-shift-result centroids labels n-iter) fit)
  (list (host-matrix->list* centroids) (host-vector->list labels) n-iter))

(define (centroids-of fit)
  (host-matrix->list* (mean-shift-result-centroids fit)))

(test-case "centroids come in order of the samples near them"
  (check-equal? (values-of (mean-shift-fit line #:bandwidth 4))
                '(((11.5) (1.0) (30.0)) (1 1 1 0 0 0 0 2) 1)))

(test-case "seeds, bins and cluster-all"
  (define seeds (list*->host-matrix '((11) (500))))
  (match-define (list centroids labels _)
    (values-of (mean-shift-fit line #:bandwidth 4 #:seeds seeds #:cluster-all #f)))
  (check-equal? centroids '((11.5)))
  (check-equal? labels '(-1 -1 -1 0 0 0 0 -1))
  (check-equal? (host-matrix->list* seeds) '((11.0) (500.0)))
  (define more-seeds
    (list*->host-matrix (for/list ([x (in-range 20)])
                          (list x))))
  (check-equal? (centroids-of (mean-shift-fit line #:bandwidth 4 #:seeds more-seeds))
                '((11.5) (1.0) (6.0)))
  (check-equal? (centroids-of (mean-shift-fit line #:bandwidth 4 #:bin-seeding #t #:min-bin-freq 2))
                '((11.5) (1.0))))

(test-case "the bandwidth defaults to the estimate"
  (define X (noise 400 2))
  (check-equal? (values-of (mean-shift-fit X))
                (values-of (mean-shift-fit X #:bandwidth (estimate-bandwidth X))))
  (check-equal? (estimate-bandwidth X #:quantile 0) 0.0)
  (check-equal? (estimate-bandwidth X #:n-samples 400) (estimate-bandwidth X))
  (check-equal? (estimate-bandwidth X #:n-samples 1000) (estimate-bandwidth X))
  (check-equal? (estimate-bandwidth X #:n-samples 50) (estimate-bandwidth X #:n-samples 50))
  (check-not-equal? (estimate-bandwidth X #:n-samples 50)
                    (estimate-bandwidth X #:n-samples 50 #:random-state 1)))

(test-case "predicting the training rows returns their labels"
  (define X (noise 500 3))
  (match-define (mean-shift-result centroids labels _) (mean-shift-fit X #:bandwidth 0.4))
  (check-true (< 1 (host-matrix-rows centroids) 100))
  (check-equal? (host-vector->list (mean-shift-predict centroids X)) (host-vector->list labels)))

(test-case "fits side by side on any number of threads agree"
  (define X (noise 4000 2))
  (define (fit threads)
    (parameterize ([current-thread-count threads])
      (values-of (mean-shift-fit X #:bandwidth 0.1))))
  (define fits
    (for/list ([threads (in-list '(1 2 3 4))])
      (thread #:keep 'results (lambda () (fit threads)))))
  (define alone (fit 1))
  (for ([result (in-list (map thread-wait fits))])
    (check-equal? result alone)))

(test-case "a parameter set stands for its keywords"
  (define params (mean-shift-params #:bandwidth 4 #:cluster-all #f))
  (check-equal? (values-of (mean-shift-fit line #:params params))
                (values-of (mean-shift-fit line #:bandwidth 4 #:cluster-all #f))))

(test-case "a refused call names its argument"
  (check-refusals ["mean-shift-fit: X: expected a host-matrix, got 5" (mean-shift-fit 5)]
                  ["mean-shift-fit: X: expected finite values, got +nan.0 at row 1, column 0"
                   (mean-shift-fit (list*->host-matrix '((1) (+nan.0))))]
                  ["mean-shift-fit: bandwidth: expected a finite real of more than 0, got 0"
                   (mean-shift-fit line #:bandwidth 0)]
                  ["mean-shift-fit: bandwidth: the value is too small for its square"
                   (mean-shift-fit line #:bandwidth 1e-300 #:bin-seeding #t)]
                  ["mean-shift-fit: bandwidth: the estimate is 0, since many rows are equal; give one"
                   (mean-shift-fit (list*->host-matrix '((1) (1) (1) (1))))]
                  ["mean-shift-fit: seeds: expected the 1 columns of X, got 2"
                   (mean-shift-fit line #:seeds (list*->host-matrix '((1 2))))]
                  ["mean-shift-fit: seeds: no sample is within the bandwidth of any"
                   (mean-shift-fit line #:bandwidth 4 #:seeds (list*->host-matrix '((500))))]
                  ["mean-shift-fit: min-bin-freq: expected an exact integer of at least 1, got 0"
                   (mean-shift-fit line #:min-bin-freq 0)]
                  ["mean-shift-fit: max-iter: expected an exact integer of at least 0, got -1"
                   (mean-shift-fit line #:max-iter -1)]
                  ["estimate-bandwidth: quantile: expected a real from 0 to 1, got 2"
                   (estimate-bandwidth line #:quantile 2)]
                  ["estimate-bandwidth: n-samples: expected an exact integer of at least 1, got 0"
                   (estimate-bandwidth line #:n-samples 0)]
                  ["mean-shift-predict: X: expected the 2 columns of centroids, got 1"
                   (mean-shift-predict (list*->host-matrix '((1 2))) line)]))
