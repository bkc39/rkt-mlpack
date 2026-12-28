#lang racket/base

(require (only-in "bounded-format.rkt" bounded-format))

(provide raise-mlpack
         (struct-out exn:fail:mlpack))

(struct exn:fail:mlpack exn:fail ())

(define (raise-mlpack who message . args)
  (raise (exn:fail:mlpack
          (string-append (symbol->string who) ": " (apply bounded-format message args))
          (current-continuation-marks))))
