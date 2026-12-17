#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path tsvd.py "python/tsvd.py")

(define datasets '("iris" "wine" "digits" "blobs" "wide"))

(test-twin "fits agree"
  (define matrices
    (for/hash ([data (in-list datasets)])
      (values data (list*->host-matrix (rows-of tsvd.py data)))))
  (check-twin
   tsvd.py
   (for*/list ([data (in-list datasets)]
               [n-components (in-list '(1 3))])
     (hasheq 'ask "fit" 'data data 'n-components n-components))
   (lambda (request theirs)
     (match-define (hash* ['data data] ['n-components n-components]) request)
     (match-define (hash* ['components their-components]
                          ['explained-variance their-variance]
                          ['explained-variance-ratio their-ratio]
                          ['singular-values their-singular]
                          ['scores their-scores]
                          ['restored their-restored])
       theirs)
     (define-values (fit scores)
       (tsvd-fit-transform (hash-ref matrices data) #:n-components n-components #:n-iter 30))
     (match-define (tsvd-result components variance ratio singular) fit)
     (check-close (host-matrix->list* components) their-components)
     (check-close (host-vector->list variance) their-variance)
     (check-close (host-vector->list ratio) their-ratio)
     (check-close (host-vector->list singular) their-singular)
     (check-close (host-matrix->list* scores) their-scores)
     (check-close (host-matrix->list* (tsvd-inverse-transform fit scores)) their-restored))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults tsvd.py (tsvd-params)))
