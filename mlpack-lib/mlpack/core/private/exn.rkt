#lang racket/base

(require (only-in racket/list drop-right last)
         (only-in "bounded-format.rkt" bounded-format))

(provide problem-guard
         raise-mlpack
         (struct-out exn:fail:mlpack))

(struct exn:fail:mlpack exn:fail ())

(define (raise-mlpack who message . args)
  (raise (exn:fail:mlpack
          (string-append (symbol->string who) ": " (apply bounded-format message args))
          (current-continuation-marks))))

;; A struct guard from a procedure that returns what is wrong with the fields, or #f.
(define ((problem-guard problem) . arguments)
  (define fields (drop-right arguments 1))
  (define message (apply problem fields))
  (when message
    (raise-mlpack (last arguments) "~a" message))
  (apply values fields))
