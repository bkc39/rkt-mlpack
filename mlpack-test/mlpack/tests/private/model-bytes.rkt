#lang racket/base

;; A second encoder of the saved-model format, written from its description and
;; sharing no code with the library's.

(require (only-in mlpack/core host-matrix->list* host-matrix-cols host-matrix-rows mlpack-version)
         (only-in racket/list append*)
         (only-in racket/match match)
         (only-in racket/string string-join))

(provide body-of
         int64-max
         invalid
         mlpack-u16s
         reseal
         rows-item
         rows-problems
         rows-settings
         sealed
         setting
         two-classes)

(define magic #"\211rktmlpk")

(define (unsigned n size)
  (integer->integer-bytes n size #f #f))

(define ((unsigned-of size) n)
  (unsigned n size))

(define (f64 x)
  (real->floating-point-bytes x 8 #f))

(define (i64 n)
  (integer->integer-bytes n 8 #t #f))

(define (item->bytes item)
  (match item
    [`(u8 ,ns ...) (apply bytes ns)]
    [`(u16 ,ns ...) (apply bytes-append (map (unsigned-of 2) ns))]
    [`(u32 ,ns ...) (apply bytes-append (map (unsigned-of 4) ns))]
    [`(u64 ,ns ...) (apply bytes-append (map (unsigned-of 8) ns))]
    [`(f64 ,xs ...) (apply bytes-append (map f64 xs))]
    [`(str ,s)
     (define utf-8 (string->bytes/utf-8 s))
     (bytes-append (unsigned (bytes-length utf-8) 8) utf-8)]
    [`(count ,n) (unsigned n 8)]
    [`(f64s ,xs ...) (apply bytes-append (unsigned (length xs) 8) (map f64 xs))]
    [`(i64s ,ns ...) (apply bytes-append (unsigned (length ns) 8) (map i64 ns))]
    [`(f64-matrix ,rows ,cols ,xs ...)
     (apply bytes-append (unsigned rows 8) (unsigned cols 8) (map f64 xs))]
    [`(i64-matrix ,rows ,cols ,ns ...)
     (apply bytes-append (unsigned rows 8) (unsigned cols 8) (map i64 ns))]
    [`(raw ,b) b]))

(define (sealed items #:version [version 1])
  (define body (apply bytes-append (map item->bytes items)))
  (bytes-append magic (unsigned version 2) (sha256-bytes body) body))

(define (body-of b)
  (subbytes b 42))

(define (reseal b)
  (bytes-append (subbytes b 0 10) (sha256-bytes b 42) (body-of b)))

(define mlpack-u16s
  (match (regexp-match #px"^([0-9]+)\\.([0-9]+)\\.([0-9]+)$" mlpack-version)
    [(list _ major minor patch) `(u16 ,@(map string->number (list major minor patch)))]))

(define two-classes '((u8 2) (u8 0) (count 2) (str "a") (str "b")))

(define (invalid . where-and-detail)
  (string-append "bytes->model: the model is not valid: " (string-join where-and-detail ": ")))

(define int64-max (sub1 (expt 2 63)))

(define (setting overrides key default)
  (match (assq key overrides)
    [(list _ value) value]
    [#f default]))

(define (rows-item overrides)
  `(f64-matrix ,(setting overrides 'rows 3)
               ,(setting overrides 'cols 1)
               ,@(setting overrides 'values '(0.0 1.0 2.0))))

(define (rows-settings X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  `((rows ,rows) (cols ,cols)
                 (values ,(append* (host-matrix->list* X)))
                 (n-samples-fit ,rows)
                 (n-features-in ,cols)))

(define rows-problems
  '((((rows 0) (values ())) "rows: expected at least 1 row and 1 column, got 0 by 1")
    (((cols 0) (values ())) "rows: expected at least 1 row and 1 column, got 3 by 0")
    (((values (0.0 +nan.0 2.0))) "rows: expected finite values, got +nan.0 at row 1, column 0")
    (((values (0.0 1.0 -inf.0))) "rows: expected finite values, got -inf.0 at row 2, column 0")
    (((values (+inf.0 1.0 2.0))) "rows: expected finite values, got +inf.0 at row 0, column 0")
    (((values (+nan.0 1.0 2.0))) "rows: expected finite values, got +nan.0 at row 0, column 0")
    (((values (-inf.0 1.0 2.0))) "rows: expected finite values, got -inf.0 at row 0, column 0")
    (((values (0.0 1e300 2.0))) "rows: the values are too large for their distances")))
