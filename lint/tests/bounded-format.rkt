#lang racket/base

(require (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/exn raise-mlpack))

(provide accept
         refuse)

(define (accept v)
  (raise-mlpack 'accept "expected a list, got ~e" v)
  (raise-mlpack 'accept "~a" (bounded-format "expected a list, got ~e" v))
  (raise-mlpack 'accept "~a" (format "expected ~a, got ~s" 1 2))
  (raise-mlpack 'accept "~a" (format "~~e shows ~a and ~~~~v" 1))
  (raise-mlpack 'accept "~a" (format "~a shows a value" "~e"))
  (error 'accept "~a shows a value" "~e")
  (raise-user-error 'accept "~a shows a value" "~e")
  (log-error "~a shows a value" "~e")
  (case v
    [(format "~e") (accept 1)]
    [else (accept 2)])
  (list '(format "~e" v) `(error 'accept "~e" ,v) `(accepted `(shown ,(format "~e" v)))))

;; Not seen: a message that is no literal, ~e of racket/format, raise-argument-error,
;; the other log- forms, and ~a or ~s of a caller's value. A local procedure that is
;; named as one of these is taken for it.
(define (refuse v)
  (raise-mlpack 'refuse "~a" (format "expected a list, got ~e" v))
  (raise-mlpack 'refuse "~a" (format "got ~.a" v))
  (raise-mlpack 'refuse "~a" (format "~~~e" v))
  (raise-mlpack 'refuse "~a" (apply format "got ~e" (list v)))
  (printf "got ~e" v)
  (eprintf "got ~e" v)
  (fprintf (current-error-port) "got ~e" v)
  (error 'refuse "expected a list, got ~v" v)
  (raise-user-error 'refuse "expected a list, got ~e" v)
  (apply raise-user-error 'refuse "got ~e" (list v))
  (log-error "got ~e" v)
  `(refused ,(format "got ~e" v))
  `(refused `(shown ,,(format "got ~e" v)))
  `#(refused ,(format "got ~e" v))
  `#&
  ,(format "got ~e" v)
  `#hash((refused . ,(format "got ~e" v)))
  `#s(refused ,(format "got ~e" v)))
