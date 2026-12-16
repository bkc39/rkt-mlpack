#lang racket/base

(require mlpack/cluster
         mlpack/core
         (only-in racket/list group-by)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt"
                  check-close
                  check-defaults
                  check-twin
                  rows-of
                  same-rounding?
                  test-twin))

(define-runtime-path single-linkage.py "python/single_linkage.py")

(define check-distances (if same-rounding? check-equal? check-close))

;; scikit-learn numbers the clusters in another order.
(define (groups labels)
  (define rows
    (for/list ([label (in-list labels)]
               [row (in-naturals)])
      (cons label row)))
  (map (lambda (group) (map cdr group)) (group-by car rows)))

(define (check-fits data #:counts counts #:thresholds thresholds #:same-children? same-children?)
  (define X (list*->host-matrix (rows-of single-linkage.py data)))
  (define cuts
    (append (for/list ([n-clusters (in-list counts)])
              (single-linkage-params #:n-clusters n-clusters))
            (for/list ([threshold (in-list thresholds)])
              (single-linkage-params #:distance-threshold threshold))))
  (check-twin single-linkage.py
              (for/list ([params (in-list cuts)])
                (hasheq 'ask "fit" 'data data 'params params))
              (lambda (request theirs)
                (match-define (single-linkage-result labels children distances)
                  (single-linkage-fit X #:params (hash-ref request 'params)))
                (check-equal? (groups (host-vector->list labels)) (groups (hash-ref theirs 'labels)))
                (check-distances (host-vector->list distances) (hash-ref theirs 'distances))
                (when same-children?
                  (check-equal? (host-matrix->list* children)
                                (map (lambda (pair) (sort pair <)) (hash-ref theirs 'children)))))))

(test-twin "fits agree"
  (check-fits "moons" #:counts '(1 2 9 400 1000) #:thresholds '(0 0.1 0.15 10) #:same-children? #t)
  (check-fits "blobs" #:counts '(2 12 40) #:thresholds '(3.5) #:same-children? #t)
  (check-fits "wine" #:counts '(2 3 10) #:thresholds '(30.5) #:same-children? #f))

(test-twin "cuts between equal merges agree where no tie crosses them"
  (check-fits "iris"
              #:counts '(2 3)
              #:thresholds (if same-rounding?
                               '(0.1 0.3 0.5 0.52 0.72)
                               '(0.52 0.72))
              #:same-children? #f))

(test-twin "the default is scikit-learn's"
  (check-defaults single-linkage.py (single-linkage-params)))
