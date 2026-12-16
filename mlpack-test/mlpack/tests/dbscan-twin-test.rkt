#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" check-defaults check-twin rows-of same-rounding? test-twin))

(define-runtime-path dbscan.py "python/dbscan.py")

(define radii
  (hash "iris" (if same-rounding?
                   '(0.3 0.5 0.9)
                   '(0.32 0.52 0.92))
        "wine" '(20 35 60)
        "blobs" '(1.8 2.5 3.5)
        "moons" '(0.05 0.1 0.2)
        "digits" '(18 22)))

(test-twin "fits agree"
  (define matrices
    (for/hash ([data (in-hash-keys radii)])
      (values data (list*->host-matrix (rows-of dbscan.py data)))))
  (check-twin
   dbscan.py
   (for*/list ([(data eps-list) (in-hash radii)]
               [eps (in-list eps-list)]
               [min-samples (in-list '(1 5 12))]
               [weighted (in-list '(#f #t))])
     (hasheq 'ask "fit" 'data data 'eps eps 'min-samples min-samples 'weighted weighted))
   (lambda (request theirs)
     (match-define (hash* ['data data] ['eps eps] ['min-samples min-samples] ['weighted weighted])
       request)
     (match-define (hash* ['labels labels] ['core core] ['sample-weight weight]) theirs)
     (define fit
       (dbscan-fit (hash-ref matrices data)
                   #:eps eps
                   #:min-samples min-samples
                   #:sample-weight (and weighted (list->host-vector weight))))
     (check-equal? (host-vector->list (dbscan-result-labels fit)) labels)
     (check-equal? (host-vector->list (dbscan-result-core-sample-indices fit)) core))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults dbscan.py (dbscan-params)))
