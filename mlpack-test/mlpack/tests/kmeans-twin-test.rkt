#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/list take)
         (only-in racket/match == match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in racket/string string-replace)
         rackunit
         (only-in "private/twin.rkt" ask-twin test-twin))

(define-runtime-path kmeans.py "python/kmeans.py")

(define (ask-one request)
  (match-define (list answer) (ask-twin kmeans.py (list request)))
  answer)

(define (rows-of data)
  (hash-ref (ask-one (hasheq 'ask "rows" 'data data)) 'rows))

(define (check-close got want [tolerance 1e-9])
  (check-equal? (length got) (length want))
  (for ([g (in-list got)]
        [w (in-list want)])
    (if (list? g)
        (check-close g w tolerance)
        (check-within g w (* tolerance (max 1.0 (abs w)))))))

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
  (define cases
    (for*/list ([init (in-list inits)]
                [tol (in-list '(1e-4 0))])
      (list init tol)))
  (define answers
    (ask-twin kmeans.py
              (for/list ([case (in-list cases)])
                (match-define (list init tol) case)
                (hasheq 'ask "fit" 'data data 'init init 'tol tol))))
  (for* ([(case theirs) (in-parallel cases answers)]
         [algorithm (in-list algorithms)])
    (match-define (list init tol) case)
    (with-check-info (['data data] ['clusters (length init)] ['tol tol] ['algorithm algorithm])
                     (check-fit X theirs algorithm (list*->host-matrix init) tol))))

(test-twin "the twin is the pinned scikit-learn"
  (check-equal? (ask-one (hasheq 'ask "version")) (hasheq 'version "1.8.0")))

(test-twin "fits from the same centres agree"
  (for ([data (in-list '("iris" "wine" "blobs"))])
    (define rows (rows-of data))
    (check-fits data rows (list (every-nth rows 3) (every-nth rows 7) (every-nth rows 12)))))

(test-twin "fits agree when a cluster starts empty"
  (define rows (rows-of "blobs"))
  (define (away distance)
    (for/list ([_ (in-range 10)])
      distance))
  (check-fits "blobs"
              rows
              (list (cons (away 1e4) (every-nth rows 6))
                    (append (every-nth rows 6) (list (away 1e4) (away -2e4))))))

(test-twin "fits agree when a cluster stays empty or gives away its last row"
  (check-fits "repeats" (rows-of "repeats") '(((0) (5) (1000))))
  (check-fits "line" (rows-of "line") '(((1) (40) (1000) (2000)))))

(define (mean xs)
  (/ (apply + xs) (length xs)))

(test-twin "the starting centres are as good"
  (define X (list*->host-matrix (rows-of "digits")))
  (define seeds 40)
  (for ([init (in-list '(k-means++ random))])
    (define theirs
      (hash-ref (ask-one (hasheq 'ask "inertias"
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

(define (racket-name key)
  (string->symbol (string-replace (symbol->string key) "_" "-")))

(test-twin "the defaults are scikit-learn's"
  (define theirs
    (for/hasheq ([(key value) (in-hash (ask-one (hasheq 'ask "params")))])
      (values (racket-name key)
              (match value
                [(? string?) (string->symbol value)]
                [_ value]))))
  (for ([(key value) (in-hash (kmeans-params))]
        #:unless (eq? key 'random-state))
    (check-equal? value (hash-ref theirs key) (symbol->string key))))
