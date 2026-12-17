#lang racket/base

(require mlpack/core
         mlpack/neighbors
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one check-close check-twin rows-of test-twin))

(define-runtime-path neighbors.py "python/neighbors.py")

;; The neighbours that are nearer or farther than those beside them. The last
;; can be as near as one that is missing.
(define (distinct distances indices)
  (for/list ([before (in-list (cons -inf.0 distances))]
             [distance (in-list distances)]
             [after (in-list (cdr distances))]
             [index (in-list indices)]
             #:when (< (+ before 1e-9) distance (- after 1e-9)))
    index))

(define names '("iris" "wine" "blobs" "moons" "digits"))

(define (load-matrices)
  (for/hash ([data (in-list names)])
    (values data (list*->host-matrix (rows-of neighbors.py data)))))

(test-twin "distances agree, and so do neighbours at different distances"
  (define matrices (load-matrices))
  (check-twin
   neighbors.py
   (for*/list ([data (in-list names)]
               [metric (in-list '("euclidean" "manhattan" "chebyshev" "cosine"))]
               [queries (in-list '(#t #f))])
     (hasheq 'ask "kneighbors" 'data data 'metric metric 'n-neighbors 6 'queries queries))
   (lambda (request theirs)
     (match-define (hash* ['data data] ['metric metric] ['n-neighbors k] ['queries queries?]) request)
     (match-define (hash* ['queries queries] ['distances distances] ['indices indices]) theirs)
     (define fitted
       (nearest-neighbors-fit (hash-ref matrices data)
                              #:n-neighbors k
                              #:metric (string->symbol metric)))
     (define-values (our-distances our-indices)
       (nearest-neighbors-kneighbors fitted (and queries? (list*->host-matrix queries))))
     (check-close (host-matrix->list* our-distances) distances 1e-12)
     (for ([row (in-list distances)]
           [ours (in-list (host-matrix->list* our-indices))]
           [theirs (in-list indices)])
       (check-equal? (distinct row ours) (distinct row theirs))))))

(test-twin "the default count is scikit-learn's"
  (check-equal? (hash-ref (nearest-neighbors-params) 'n-neighbors)
                (hash-ref (ask-one neighbors.py (hasheq 'ask "params")) 'n_neighbors)))
