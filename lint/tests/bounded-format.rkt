#lang racket/base

(require (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/exn raise-mlpack))

(provide refuse)

(define (refuse v)
  (raise-mlpack 'refuse "expected a list, got ~e" v)
  (raise-mlpack 'refuse "~a" (bounded-format "expected a list, got ~e" v))
  (raise-mlpack 'refuse "~a" (format "expected ~a, got ~s" 1 2))
  (raise-mlpack 'refuse "~a" (format "expected a list, got ~e" v))
  (raise-mlpack 'refuse "~a" (format "got ~.a" v))
  (error 'refuse "expected a list, got ~v" v))
