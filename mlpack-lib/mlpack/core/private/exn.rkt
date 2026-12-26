#lang racket/base

(require (only-in racket/match match-define)
         (only-in "bounded-format.rkt" bounded-format))

(provide check-fields
         problem-guard
         raise-mlpack
         (struct-out exn:fail:mlpack))

(struct exn:fail:mlpack exn:fail ())

(define (raise-mlpack who message . args)
  (raise (exn:fail:mlpack
          (string-append (symbol->string who) ": " (apply bounded-format message args))
          (current-continuation-marks))))

(define (check-fields who problem . fields)
  (define message (apply problem fields))
  (when message
    (raise-mlpack who "~a" message)))

;; A struct guard from a procedure that returns what is wrong with the fields, or #f.
(define ((problem-guard problem) . arguments)
  (match-define (list fields ... name) arguments) ;; noqa
  (apply check-fields name problem fields)
  (apply values fields))
