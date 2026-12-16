#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/list take)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path mean-shift.py "python/mean_shift.py")

(define bandwidths (hash "iris" '(0.83 1.21) "wine" '(95.5 310.5) "moons" '(0.21 0.6)))

(define (fit-request data n-seeds params)
  (hasheq 'ask "fit" 'data data 'n-seeds n-seeds 'params params))

(define (requests-for data)
  (append (list (fit-request data 0 (mean-shift-params))
                (fit-request data 0 (mean-shift-params #:bin-seeding #t))
                (fit-request data 0 (mean-shift-params #:bin-seeding #t #:min-bin-freq 4))
                (fit-request data 0 (mean-shift-params #:max-iter 2))
                (fit-request data 5 (mean-shift-params #:cluster-all #f))
                (fit-request data 20 (mean-shift-params)))
          (for/list ([bandwidth (in-list (hash-ref bandwidths data))])
            (fit-request data 0 (mean-shift-params #:bandwidth bandwidth #:cluster-all #f)))))

(test-twin "fits agree"
  (for ([data (in-hash-keys bandwidths)])
    (define rows (rows-of mean-shift.py data))
    (define X (list*->host-matrix rows))
    (define reversed (list*->host-matrix (reverse rows)))
    (check-twin mean-shift.py
                (requests-for data)
                (lambda (request theirs)
                  (match-define (hash* ['n-seeds n-seeds] ['params params]) request)
                  (define seeds (and (positive? n-seeds) (list*->host-matrix (take rows n-seeds))))
                  (match-define (mean-shift-result centroids labels n-iter)
                    (mean-shift-fit X #:params params #:seeds seeds))
                  (check-close (host-matrix->list* centroids) (hash-ref theirs 'centroids))
                  (check-equal? (host-vector->list labels) (hash-ref theirs 'labels))
                  (check-equal? n-iter (hash-ref theirs 'n-iter))
                  (check-equal? (host-vector->list (mean-shift-predict centroids reversed))
                                (hash-ref theirs 'predict))))))

(test-twin "bandwidths agree"
  (for ([data (in-hash-keys bandwidths)])
    (define X (list*->host-matrix (rows-of mean-shift.py data)))
    (check-twin mean-shift.py
                (for/list ([quantile (in-list '(0 0.1 0.3 0.77 1))])
                  (hasheq 'ask "bandwidth" 'data data 'quantile quantile))
                (lambda (request theirs)
                  (define bandwidth (estimate-bandwidth X #:quantile (hash-ref request 'quantile)))
                  (check-close (list bandwidth) (list (hash-ref theirs 'bandwidth)))))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults mean-shift.py (mean-shift-params)))
