#lang racket/base

(require (only-in mlpack/core exn:fail:mlpack? flvector->host-matrix)
         (only-in racket/flonum for/flvector)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define)

(provide check-refusals
         noise)

(define (noise rows cols)
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed 1)
    (flvector->host-matrix
     (for/flvector #:length (* rows cols) ([_ (in-range (* rows cols))]) (random))
     rows
     cols)))

(define (refused message thunk)
  (check-exn (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) message))) thunk message))

(define-syntax-parse-rule (check-refusals [message:expr call:expr] ...)
  (begin
    (refused message (lambda () call)) ...))
