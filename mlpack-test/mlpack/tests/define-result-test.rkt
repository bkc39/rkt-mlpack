#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/exn check-fields)
         (only-in racket/list first)
         (only-in racket/match match match-define)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/boxes.rkt" box-calls box-result box-result-weight make-box)
         (only-in "private/expansion.rkt" expansion-message)
         (only-in "private/laws.rkt" check-refusals))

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

(define-result checked-result (low high) #:problem out-of-order #:public (low))

(define (out-of-order low high)
  (and (> low high) (format "~a is above ~a" low high)))

(test-case "a declaration's #:problem refuses a value where it is made, and names the type"
  (check-equal? (checked-result-high (checked-result 1 2)) 2)
  (check-refusals ["checked-result: 3 is above 2" (checked-result 3 2)]))

(test-case "the fields that a fit checks first are refused in the fit's name"
  (check-refusals ["checked-fit: 3 is above 2" (check-fields 'checked-fit out-of-order 3 2)])
  (check-equal? (check-fields 'checked-fit out-of-order 1 2) (void)))

(define-result shadowing-result
               (first rest)
               #:problem (lambda (a b) (and (> (first (list a b)) 0) "a positive first"))
               #:public (first))

(test-case "a field's name does not capture the same name in #:problem"
  (check-equal? (shadowing-result-rest (shadowing-result 0 1)) 1)
  (check-refusals ["shadowing-result: a positive first" (shadowing-result 1 2)]))

(define (declaration-message declaration)
  (expansion-message `(module declared racket/base
                        (require (only-in mlpack/core/private/define-result define-result))
                        ,(cons 'define-result declaration))))

(define refused-declarations
  '(((a-result (b c) #:public (c d)) #rx"^a-result-d: unbound identifier$")
    ((a-result (b c) #:public (c c)) #rx"^define-result: duplicate accessor")
    ((a-result (b c) #:public ()) #rx"^define-result: expected more terms")
    ((a-result ()) #rx"^define-result: expected more terms")))

(test-case "a declaration names each of its accessors once, and only ones that exist"
  (check-equal? (declaration-message '(a-result (b c) #:public (c))) 'expanded)
  (for ([row (in-list refused-declarations)])
    (match-define (list declaration expected) row)
    (check-regexp-match expected (declaration-message declaration))))
