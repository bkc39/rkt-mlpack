#lang racket/base

(provide raise-mlpack
         (struct-out exn:fail:mlpack))

(struct exn:fail:mlpack exn:fail ())

(define (raise-mlpack who message . args)
  (raise (exn:fail:mlpack (string-append (symbol->string who) ": " (apply format message args))
                          (current-continuation-marks))))
