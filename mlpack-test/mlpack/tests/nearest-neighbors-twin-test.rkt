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

;; No distance in the data is as close to one of these as rounding is.
(define radii
  (hash "iris" (hash "euclidean" 0.52 "manhattan" 0.83 "chebyshev" 0.37 "cosine" 0.0011)
        "wine" (hash "euclidean" 35.0 "cosine" 0.0007)
        "moons" (hash "euclidean" 0.1 "manhattan" 0.1 "chebyshev" 0.1 "cosine" 0.02)
        "digits" (hash "euclidean" 22.1 "chebyshev" 9.5 "cosine" 0.1)))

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

(test-twin "the rows within a radius agree"
  (define matrices (load-matrices))
  (check-twin
   neighbors.py
   (for*/list ([(data limits) (in-hash radii)]
               [(metric radius) (in-hash limits)]
               [queries (in-list '(#t #f))])
     (hasheq 'ask "radius_neighbors" 'data data 'metric metric 'radius radius 'queries queries))
   (lambda (request theirs)
     (match-define (hash* ['data data] ['metric metric] ['radius radius] ['queries queries?]) request)
     (match-define (hash* ['queries queries] ['distances distances] ['indices indices]) theirs)
     (define fitted
       (nearest-neighbors-fit (hash-ref matrices data)
                              #:radius radius
                              #:metric (string->symbol metric)))
     (define-values (our-distances our-indices)
       (nearest-neighbors-radius-neighbors fitted (and queries? (list*->host-matrix queries))))
     (check-close (map host-vector->list (vector->list our-distances)) distances 1e-12)
     (check-equal? (for/list ([row (in-vector our-indices)])
                     (sort (host-vector->list row) <))
                   indices))))

(test-twin "the defaults are scikit-learn's"
  (define theirs (ask-one neighbors.py (hasheq 'ask "params")))
  (define ours (nearest-neighbors-params))
  (check-equal? (hash-ref ours 'n-neighbors) (hash-ref theirs 'n_neighbors))
  (check-equal? (hash-ref ours 'radius) (hash-ref theirs 'radius)))
