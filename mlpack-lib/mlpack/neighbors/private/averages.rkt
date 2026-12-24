#lang racket/base

(require (only-in mlpack/core/private/array flvector->host-matrix host-matrix-ref host-matrix-rows)
         (only-in mlpack/core/private/define-saved define-model-record)
         (only-in mlpack/core/private/scalars choice-code choice-problem)
         (only-in racket/flonum fl* fl+ fl/ flvector-ref flvector-set! make-flvector)
         (only-in racket/match match-define)
         (only-in "search.rkt"
                  check-neighbors
                  fit-search-tree
                  ranked
                  search-tree-codec
                  search-tree-rows))

(provide averages-codec
         averages-terms
         averages-tree
         averages-width
         fit-averages
         neighbor-averages)

;; terms: for each fitted row, the (column . value) pairs that it adds.
(struct averages (tree terms width n-neighbors weights))

;; Each weight is a share of the nearest row's, which is never too large.
(define weight-functions
  (hasheq 'uniform (lambda (_nearest _distance) 1.0)
          'distance (lambda (nearest distance)
                      (if (zero? distance)
                          1.0
                          (fl/ nearest distance)))))

(define (fit-averages who X terms width n-neighbors weights metric)
  (check-neighbors who n-neighbors (host-matrix-rows X))
  (choice-code who 'weights weight-functions weights)
  (averages (fit-search-tree who X metric) terms width n-neighbors weights))

(define (averages-problem tree terms width n-neighbors weights)
  (define rows (search-tree-rows tree))
  (define outside
    (for*/first ([(row-terms row) (in-parallel terms (in-naturals))]
                 [term (in-list row-terms)]
                 #:unless (< (car term) width))
      (format "terms: expected columns below ~a, got ~a at row ~a" width (car term) row)))
  (cond
    [(not (= (vector-length terms) rows))
     (format "terms: expected ~a rows of terms, got ~a" rows (vector-length terms))]
    [(zero? width) "width: expected at least 1, got 0"]
    [outside]
    [(not (<= 1 n-neighbors rows))
     (format "n-neighbors: expected an exact integer from 1 to ~a, got ~a" rows n-neighbors)]
    [(not (hash-has-key? weight-functions weights))
     (choice-problem 'weights weight-functions weights)]
    [else #f]))

(define-model-record averages-codec
                     averages
                     #:problem averages-problem
                     [tree (codec search-tree-codec)]
                     [terms (vector-of (list-of (pair-of count flonum)))]
                     [width count]
                     [n-neighbors count]
                     [weights symbol])

;; The unit keeps the sum of the weights below 1, so that no average overflows.
(define (neighbor-averages who fitted X)
  (match-define (averages tree terms width n-neighbors weights) fitted)
  (define weight-of (hash-ref weight-functions weights))
  (define-values (distances indices) (ranked who tree X n-neighbors))
  (define unit (expt 2.0 (- (integer-length n-neighbors))))
  (define rows (host-matrix-rows distances))
  (define sums (make-flvector (* rows width)))
  (for ([row (in-range rows)])
    (define start (* row width))
    (define nearest (host-matrix-ref distances row 0))
    (define total
      (for/fold ([total 0.0]) ([i (in-range n-neighbors)])
        (define weight (fl* unit (weight-of nearest (host-matrix-ref distances row i))))
        (for ([term (in-list (vector-ref terms (host-matrix-ref indices row i)))])
          (define place (+ start (car term)))
          (flvector-set! sums place (fl+ (flvector-ref sums place) (fl* weight (cdr term)))))
        (fl+ total weight)))
    (for ([place (in-range start (+ start width))])
      (flvector-set! sums place (fl/ (flvector-ref sums place) total))))
  (flvector->host-matrix sums rows width))
