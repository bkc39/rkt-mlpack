#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/list take)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path kmeans.py "python/kmeans.py")

(define (every-nth rows k)
  (define step (quotient (length rows) k))
  (for/list ([row (in-list rows)]
             [i (in-range (* k step))]
             #:when (zero? (modulo i step)))
    row))

(define (check-fit X theirs algorithm init tol)
  (match-define (hash-table ('centroids centroids)
                            ('labels labels)
                            ('inertia inertia)
                            ('n-iter n-iter)
                            ('predict predicted)
                            ('transform distances)
                            ('score score))
    theirs)
  (define fit (kmeans-fit X #:init init #:tol tol #:algorithm algorithm))
  (define fitted (kmeans-result-centroids fit))
  (define rows (host-matrix->list* X))
  (check-equal? (host-vector->list (kmeans-result-labels fit)) labels)
  (check-equal? (kmeans-result-n-iter fit) n-iter)
  (check-close (host-matrix->list* fitted) centroids)
  (check-close (list (kmeans-result-inertia fit)) (list inertia))
  (check-equal? (host-vector->list (kmeans-predict fitted (list*->host-matrix (reverse rows))))
                predicted)
  (check-close (host-matrix->list*
                (kmeans-transform fitted (list*->host-matrix (take rows (min 20 (length rows))))))
               distances)
  (check-close (list (kmeans-score fitted X)) (list score)))

(define algorithms '(lloyd elkan pelleg-moore))

(define (check-fits data rows inits)
  (define X (list*->host-matrix rows))
  (check-twin kmeans.py
              (for*/list ([init (in-list inits)]
                          [tol (in-list '(1e-4 0))])
                (hasheq 'ask "fit" 'data data 'init init 'tol tol))
              (lambda (request theirs)
                (match-define (hash* ['init init] ['tol tol]) request)
                (for ([algorithm (in-list algorithms)])
                  (with-check-info (['algorithm algorithm])
                                   (check-fit X theirs algorithm (list*->host-matrix init) tol))))))

(test-twin "the twin is the pinned scikit-learn"
  (check-equal? (ask-one kmeans.py (hasheq 'ask "version")) (hasheq 'version "1.8.0")))

(test-twin "fits from the same centres agree"
  (for ([data (in-list '("iris" "wine" "blobs"))])
    (define rows (rows-of kmeans.py data))
    (check-fits data rows (list (every-nth rows 3) (every-nth rows 7) (every-nth rows 12)))))

(test-twin "fits agree when a cluster starts empty"
  (define rows (rows-of kmeans.py "blobs"))
  (define (away distance)
    (for/list ([_ (in-range 10)])
      distance))
  (check-fits "blobs"
              rows
              (list (cons (away 1e4) (every-nth rows 6))
                    (append (every-nth rows 6) (list (away 1e4) (away -2e4))))))

(test-twin "fits agree when a cluster stays empty or gives away its last row"
  (check-fits "repeats" (rows-of kmeans.py "repeats") '(((0) (5) (1000))))
  (check-fits "line" (rows-of kmeans.py "line") '(((1) (40) (1000) (2000)))))

(define (mean xs)
  (/ (apply + xs) (length xs)))

(test-twin "the starting centres are as good"
  (define X (list*->host-matrix (rows-of kmeans.py "digits")))
  (define seeds 40)
  (for ([init (in-list '(k-means++ random))])
    (define theirs
      (hash-ref (ask-one kmeans.py
                         (hasheq 'ask "inertias"
                                 'data "digits"
                                 'init (symbol->string init)
                                 'n-clusters 30
                                 'seeds seeds))
                'inertias))
    (define ours
      (for/list ([seed (in-range seeds)])
        (kmeans-result-inertia
         (kmeans-fit X #:n-clusters 30 #:init init #:n-init 1 #:random-state seed))))
    (check-within (/ (mean ours) (mean theirs)) 1.0 0.01 (symbol->string init))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults kmeans.py (kmeans-params)))
