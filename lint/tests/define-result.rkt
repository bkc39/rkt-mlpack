#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in racket/match match-define))

(provide make-checked
         make-computed
         make-matched
         make-private
         matched-second)

(define-result whole-result (first second))

(define-result private-result (first dead) #:public (first))

(define (make-private)
  (private-result 1 2))

(define-result matched-result (first second) #:public (first))

(define (make-matched)
  (matched-result 1 2))

(define (matched-second result)
  (match-define (matched-result _ second) result)
  second)

(define-result checked-result (first) #:problem first-problem #:public (first))

(define (first-problem first)
  (and (negative? first) "a negative first"))

(define (make-checked)
  (checked-result 1))

(define-result computed-result (items) #:public (size))

(define (computed-result-size result)
  (length (computed-result-items result)))

(define (make-computed)
  (computed-result '(1 2)))
