#lang racket/base

;; Version 1: magic, the format version (u16), the SHA-256 of the body, then the
;; body: the kind's name, mlpack's version as three u16, and the kind's fields.
;; Integers are little-endian.

(require (only-in mlpack/core/private/define-saved
                  model-kind-codec
                  model-kind-name
                  model-kind-predicate)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native mlpack-version)
         (only-in mlpack/core/private/saved
                  codec-check
                  codec-read
                  codec-write
                  cursor
                  cursor-position
                  cursor-take!
                  raise-invalid
                  string-codec)
         (only-in mlpack/core/private/scalars shown)
         (only-in racket/match match)
         (only-in "kinds.rkt" kinds))

(provide decode
         encode
         kind-of)

(define magic #"\211rktmlpk")
(define format-version 1)
(define header-size 42)

(define saved-version
  (match (regexp-match #px"^([0-9]+)\\.([0-9]+)\\.([0-9]+)$" mlpack-version)
    [(list _ major minor patch) (map string->number (list major minor patch))]
    [#f (raise-mlpack 'mlpack/model "cannot read mlpack's version ~e" mlpack-version)]))

(define kinds-by-name
  (for/hash ([kind (in-list kinds)])
    (values (model-kind-name kind) kind)))

(define (u16 n)
  (integer->integer-bytes n 2 #f #f))

(define (kind-of who model)
  (or (for/first ([kind (in-list kinds)]
                  #:when ((model-kind-predicate kind) model))
        kind)
      (raise-mlpack who "model: expected a model this library can save, got ~e" model)))

(define (encode who kind model)
  (define name (model-kind-name kind))
  (define fields (model-kind-codec kind))
  ((codec-check fields) who name model)
  (define out (open-output-bytes))
  ((codec-write string-codec) who name out)
  (for ([part (in-list saved-version)])
    (write-bytes (u16 part) out))
  ((codec-write fields) who model out)
  (define body (get-output-bytes out))
  (bytes-append magic (u16 format-version) (sha256-bytes body) body))

(define (decode who b)
  (define n (bytes-length b))
  (define (damaged)
    (raise-mlpack who "the model is damaged"))
  (define version (and (>= n 10) (integer-bytes->integer b #f #f 8 10)))
  (cond
    [(not (equal? (subbytes b 0 (min n 8)) (subbytes magic 0 (min n 8))))
     (raise-mlpack who "not a saved model")]
    [(< n 10) (damaged)]
    [(zero? version) (damaged)]
    [(> version format-version)
     (raise-mlpack who "format version ~a is newer than this library's ~a" version format-version)]
    [(< n header-size) (damaged)]
    [(not (equal? (subbytes b 10 header-size) (sha256-bytes b header-size))) (damaged)]
    [else
     (define in (cursor b header-size))
     (define name ((codec-read string-codec) who in))
     (define kind
       (hash-ref kinds-by-name
                 name
                 (lambda () (raise-mlpack who "unknown kind of model: ~a" (shown name "~a")))))
     (cursor-take! who in (* 2 (length saved-version)))
     (define model ((codec-read (model-kind-codec kind)) who in))
     (unless (= (cursor-position in) n)
       (raise-invalid who "it ends at byte ~a of ~a" (cursor-position in) n))
     model]))
