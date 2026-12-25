#lang racket/base

(require (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/exn exn:fail:mlpack?)
         (only-in mlpack/core/private/let-result let-result)
         (only-in racket/match match match-define)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/expansion.rkt" expansion-message))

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

(test-case "let-result calls each accessor it names once, in order, and none if a name is wrong"
  (check-equal? (let-result ([([w weight] depth size) (make-box)])
                  (list w depth size))
                '(7 2 5))
  (check-equal? (box-calls) '(weight depth))
  (check-exn exn:fail:mlpack?
             (lambda ()
               (let-result ([(weight depth colour) (make-box)])
                 (list weight depth colour))))
  (check-equal? (box-calls) '()))

(test-case "let-result evaluates each result once, in order, outside the names it binds"
  (define size 'outer)
  (define seen '())
  (define (noted what)
    (set! seen (cons what seen))
    (make-box))
  (check-equal? (let-result ([(size) (noted size)]
                             [() (noted 'second)]
                             [([other size]) (noted size)])
                  (list size other))
                '(5 5))
  (check-equal? (reverse seen) '(outer second outer))
  (check-exn exn:fail:mlpack?
             (lambda ()
               (let-result ([(colour) (noted 'first)]
                            [() (noted 'late)])
                 colour)))
  (check-equal? (car seen) 'first))

(test-case "the body of let-result is a let's: it can define, and its end is in tail position"
  (define (marks)
    (continuation-mark-set->list (current-continuation-marks) 'here))
  (check-equal? (let-result ([(size) (make-box)])
                  (define twice (* 2 size))
                  (list size twice))
                '(5 10))
  (check-equal? (with-continuation-mark 'here
                                        'outside
                                        (let-result ([(size) (make-box)])
                                          (with-continuation-mark 'here size (marks))))
                '(5))
  (check-equal? (let-result ()
                  5)
                5))

(test-case "a macro's own names in let-result stay apart from its user's"
  (define size 'outer)
  (define-syntax-parse-rule (inner body:expr)
    (let-result ([(size) (make-box)])
      body))
  (define-syntax-parse-rule (both name:id body:expr)
    (let-result ([(name size) (make-box)])
      (list size body)))
  (check-equal? (inner size) 'outer)
  (check-equal? (both weight weight) '(5 7))
  (check-equal? (both size size) '(5 5)))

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
