#lang racket/base

(require (only-in mlpack/core/private/define-result define-result))

(provide box-calls
         make-box)

(define-result box-result (hidden size) #:public (size depth weight))

(define calls '())

(define (box-result-depth result)
  (set! calls (cons 'depth calls))
  (length (box-result-hidden result)))

(define (box-result-weight _result)
  (set! calls (cons 'weight calls))
  7)

(define (make-box)
  (set! calls '())
  (box-result '(a b) 5))

(define (box-calls)
  (reverse calls))
