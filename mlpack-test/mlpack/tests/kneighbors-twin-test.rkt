#lang racket/base

(require mlpack/core
         mlpack/neighbors
         (only-in racket/list take)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one check-close check-twin test-twin))

(define-runtime-path kneighbors.py "python/kneighbors.py")

(define names '("iris" "wine" "digits"))

(define (load-data)
  (for/hash ([data (in-list names)])
    (values data (ask-one kneighbors.py (hasheq 'ask "rows_and_labels" 'data data)))))

(define (requests ask)
  (for*/list ([data (in-list names)]
              [weights (in-list '("uniform" "distance"))]
              [metric (in-list '("euclidean" "manhattan" "chebyshev" "cosine"))])
    (hasheq 'ask ask 'data data 'weights weights 'metric metric 'n-neighbors 4)))

(define (params-of make request)
  (make #:n-neighbors (hash-ref request 'n-neighbors)
        #:weights (string->symbol (hash-ref request 'weights))
        #:metric (string->symbol (hash-ref request 'metric))))

;; Where a neighbour left out is as near as the last, the libraries can choose
;; differently.
(define (check-decided ours theirs decided)
  (define (where-decided rows)
    (for/list ([row (in-list rows)]
               [decided? (in-list decided)]
               #:when decided?)
      row))
  (check-true (>= (length (where-decided ours)) 10))
  (check-close (where-decided ours) (where-decided theirs) 1e-9))

(test-twin "classes have scikit-learn's shares and labels"
  (define all-data (load-data))
  (check-twin kneighbors.py
              (requests "classify")
              (lambda (request theirs)
                (match-define (hash* ['X X] ['y y] ['queries queries])
                  (hash-ref all-data (hash-ref request 'data)))
                (match-define (hash* ['shares shares] ['labels labels] ['decided decided]) theirs)
                (define fitted
                  (kneighbors-classifier-fit (list*->host-matrix X)
                                             y
                                             #:params (params-of kneighbors-classifier-params
                                                                 request)))
                (define asked (list*->host-matrix queries))
                (check-decided (host-matrix->list* (kneighbors-classifier-predict-proba fitted asked))
                               shares
                               decided)
                (check-decided (kneighbors-classifier-predict fitted asked) labels decided))))

(test-twin "averages are scikit-learn's"
  (define all-data (load-data))
  (check-twin
   kneighbors.py
   (requests "regress")
   (lambda (request theirs)
     (match-define (hash* ['X X] ['queries queries]) (hash-ref all-data (hash-ref request 'data)))
     (match-define (hash* ['predictions predictions] ['decided decided]) theirs)
     (define fitted
       (kneighbors-regressor-fit (list*->host-matrix X)
                                 (list*->host-matrix (for/list ([row (in-list X)])
                                                       (take row 2)))
                                 #:params (params-of kneighbors-regressor-params request)))
     (check-decided (host-matrix->list* (kneighbors-regressor-predict fitted
                                                                      (list*->host-matrix queries)))
                    predictions
                    decided))))

(test-twin "the default count and weights are scikit-learn's"
  (for ([model (in-list '("classifier" "regressor"))]
        [params (in-list (list (kneighbors-classifier-params) (kneighbors-regressor-params)))])
    (match-define (hash* ['n_neighbors n-neighbors] ['weights weights])
      (ask-one kneighbors.py (hasheq 'ask "params" 'model model)))
    (check-equal? (hash-ref params 'n-neighbors) n-neighbors)
    (check-equal? (hash-ref params 'weights) (string->symbol weights))))
