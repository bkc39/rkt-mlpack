#lang racket/base

(require (only-in mlpack/core/private/exn exn:fail:mlpack?)
         (only-in mlpack/core/private/let-result let-result)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/boxes.rkt" box-calls make-box))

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
  (check-equal? seen '(first outer second outer)))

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
