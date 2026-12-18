#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/list remove-duplicates)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" noise)
         (only-in "private/tree-oracle.rkt"
                  check-no-ties
                  classifier-arrays
                  gini-impurity
                  node-field
                  regressor-arrays))

(define (classifier X
                    y
                    #:max-features [max-features #f]
                    #:random-state [seed 0]
                    #:max-depth [depth #f])
  (decision-tree-classifier-fit X
                                y
                                #:max-features max-features
                                #:random-state seed
                                #:max-depth depth))

(define (regressor X y #:max-features [max-features #f] #:random-state [seed 0])
  (decision-tree-regressor-fit X
                               (list->host-vector y)
                               #:max-features max-features
                               #:random-state seed))

(define (learns-its-rows? X y #:max-features max-features)
  (and (equal? (decision-tree-classifier-predict (classifier X y #:max-features max-features) X) y)
       (equal? (host-vector->list (decision-tree-regressor-predict
                                   (regressor X (map exact->inexact y) #:max-features max-features)
                                   X))
               (map exact->inexact y))))

(test-case "a node goes on past constant columns until one varies"
  (define X
    (list*->host-matrix (for/list ([i (in-range 200)])
                          (for/list ([j (in-range 100)])
                            (if (= j 37)
                                (- i 99.5)
                                0.0)))))
  (define signs
    (for/list ([i (in-range 200)])
      (if (< i 100) -1 1)))
  (check-true (learns-its-rows? X signs #:max-features 1)))

(test-case "a full tree predicts its distinct rows back, whatever max-features"
  (define digits
    (for/list ([i (in-range 300)])
      (define k (modulo (* 13 i) 4096))
      (for/list ([j (in-range 6)])
        (modulo (quotient k (expt 4 j)) 4))))
  (define y
    (for/list ([i (in-range 300)])
      (modulo (* i i) 7)))
  (for ([max-features (in-list '(1 sqrt 0.5 #f))])
    (check-true (learns-its-rows? (list*->host-matrix digits) y #:max-features max-features)
                (format "max-features ~a" max-features))))

(test-case "of equally good splits, the first drawn wins"
  (define column (host-matrix->list* (noise 200 1)))
  (define X (list*->host-matrix (map (lambda (row) (append row row)) column)))
  (define y
    (for/list ([row (in-list column)])
      (if (< (car row) 0.5) 0 1)))
  (define (first-columns fit arrays)
    (for/sum ([seed (in-range 100)])
             (if (zero? (node-field (arrays (fit X y #:random-state seed)) 'feature 0)) 1 0)))
  (check-true (<= 30 (first-columns classifier classifier-arrays) 70))
  (check-true (<= 30 (first-columns regressor regressor-arrays) 70)))

(define small (noise 300 4))
(define labels
  (for/list ([row (in-list (host-matrix->list* small))])
    (match-define (list a b c _) row)
    (if (> (+ a (* 2 b) (* 0.5 c)) 1.7) 1 0)))

(test-case "where no splits tie, the seed changes nothing when every column is tried"
  (define arrays (classifier-arrays (classifier small labels #:max-depth 4)))
  (check-no-ties arrays small labels gini-impurity)
  (for ([seed (in-list (list 1 7 (expt 2 40)))])
    (check-equal? (classifier-arrays (classifier small labels #:max-depth 4 #:random-state seed))
                  arrays)))

(test-case "where splits tie, the same seed repeats and two seeds differ"
  (define (arrays seed)
    (classifier-arrays (classifier small labels #:random-state seed)))
  (check-equal? (arrays 5) (arrays 5))
  (check-not-equal? (arrays 0) (arrays 1)))

(define six (noise 40 6 #:seed 3))
(define six-labels
  (for/list ([i (in-range 40)])
    (modulo (* i i) 2)))

(test-case "a seed draws the columns"
  (check-true
   (>= (length (remove-duplicates
                (for/list ([seed (in-range 20)])
                  (node-field (classifier-arrays
                               (classifier six six-labels #:max-features 1 #:random-state seed))
                              'feature
                              0))))
       2))
  (define golden (classifier-arrays (classifier six six-labels #:max-features 2 #:random-state 7)))
  (check-equal? (hash-ref golden 'feature)
                '(1 -2 1 -2 0 2 5 0 3 -2 -2 -2 -2 1 -2 3 3 2 -2 -2 -2 4 -2 3 -2 3 3 -2 2 -2 -2 -2 -2))
  (check-equal? (hash-ref golden 'threshold)
                '(0.05367697697710508 -2.0
                                      0.1639857238878102
                                      -2.0
                                      0.9532121293638189
                                      0.37828511772288587
                                      0.8032139983420521
                                      0.3333072455897711
                                      0.65328602431889
                                      -2.0
                                      -2.0
                                      -2.0
                                      -2.0
                                      0.19020288031599464
                                      -2.0
                                      0.4014609680752925
                                      0.25777587332236157
                                      0.7455182925490209
                                      -2.0
                                      -2.0
                                      -2.0
                                      0.25750618522551066
                                      -2.0
                                      0.7219374141802505
                                      -2.0
                                      0.8081128555553673
                                      0.7507301912763809
                                      -2.0
                                      0.6067634826076227
                                      -2.0
                                      -2.0
                                      -2.0
                                      -2.0)))
