#lang racket/base

(require (only-in mlpack/core let-result))

(provide outer
         used
         unused)

(define (used fit)
  (let-result ([(labels [n n-iter]) fit]
               [([c centroids]) fit])
    (define twice (list labels labels))
    (list twice n c)))

(define (unused fit)
  (let-result ([(labels inertia) fit])
    labels))

(define (outer labels)
  (let-result ([(labels) labels])
    3))
