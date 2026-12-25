#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in racket/match match match-define)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define)

(module boxes racket/base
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
    (reverse calls)))

(require (only-in 'boxes box-calls box-result box-result-weight make-box))

(test-case "a clause calls each accessor it names once, and none after a pattern that refuses"
  (match-define (box-result #:weight #:depth d #:size) (make-box))
  (check-equal? (list weight d size) '(7 2 5))
  (check-equal? (box-calls) '(weight depth))
  (check-equal? (match (make-box)
                  [(box-result #:depth 3 #:weight) weight]
                  [(box-result #:size) size])
                5)
  (check-equal? (box-calls) '(depth)))

(test-case "a keyword alone binds its name where the keyword is written"
  (define size 'outer)
  (define-syntax-parse-rule (inner body:expr)
    (match (make-box)
      [(box-result #:size) body]))
  (check-equal? (inner size) 'outer))

(define-namespace-anchor here)

(define (declaration-message . declaration)
  (parameterize ([current-namespace (namespace-anchor->empty-namespace here)]
                 [error-print-source-location #f])
    (namespace-require 'racket/base)
    (with-handlers ([exn:fail:syntax? exn-message])
      (expand (list 'module
                    'declared
                    'racket/base
                    '(require (only-in mlpack/core/private/define-result define-result))
                    (cons 'define-result declaration)))
      'expanded)))

(test-case "a declaration names each of its accessors once, and only ones that exist"
  (check-equal? (declaration-message 'a-result '(b c) '#:public '(c)) 'expanded)
  (check-equal? (declaration-message 'a-result '(b c) '#:public '(c d))
                "provide: provided identifier is not defined or required")
  (check-regexp-match #rx"define-result: duplicate accessor"
                      (declaration-message 'a-result '(b c) '#:public '(c c)))
  (check-pred string? (declaration-message 'a-result '(b c) '#:public '()))
  (check-pred string? (declaration-message 'a-result '())))
