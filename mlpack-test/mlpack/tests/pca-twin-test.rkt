#lang racket/base

(require (only-in json json-null)
         mlpack/core
         mlpack/decomposition
         (only-in racket/list take)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path pca.py "python/pca.py")

(define datasets '("iris" "wine" "digits" "blobs" "wide"))

(test-twin "fits agree"
  (define matrices
    (for/hash ([data (in-list datasets)])
      (values data (list*->host-matrix (rows-of pca.py data)))))
  (check-twin
   pca.py
   (for*/list ([data (in-list datasets)]
               [n-components (in-list '(#f 1 3 0.5 0.97))])
     (hasheq 'ask "fit" 'data data 'n-components (or n-components (json-null))))
   (lambda (request theirs)
     (match-define (hash* ['data data] ['n-components n-components]) request)
     (match-define (hash* ['components their-components]
                          ['explained-variance their-variance]
                          ['explained-variance-ratio their-ratio]
                          ['singular-values their-singular]
                          ['mean their-mean]
                          ['noise-variance their-noise]
                          ['projected their-projected]
                          ['restored their-restored])
       theirs)
     (define X (hash-ref matrices data))
     (define-values (fit projected)
       (pca-fit-transform X #:n-components (and (number? n-components) n-components)))
     (match-define (pca-result components variance ratio singular mean noise-variance) fit)
     (check-close (host-vector->list variance) their-variance)
     (check-close (host-vector->list ratio) their-ratio)
     (check-close (host-vector->list singular) their-singular 1e-6)
     (check-close (host-vector->list mean) their-mean)
     (check-close (list noise-variance) (list their-noise))
     (check-close (host-matrix->list* (pca-inverse-transform fit projected)) their-restored)
     (define varying (for/sum ([share (in-list their-ratio)] #:when (> share 1e-9)) 1))
     (check-close (take (host-matrix->list* components) varying) (take their-components varying))
     (check-close (for/list ([row (in-list (host-matrix->list* projected))])
                    (take row varying))
                  (for/list ([row (in-list their-projected)])
                    (take row varying))))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults pca.py (pca-params)))
