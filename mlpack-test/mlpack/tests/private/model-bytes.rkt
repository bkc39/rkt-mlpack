#lang racket/base

;; A second encoder of the saved-model format, written from its description and
;; sharing no code with the library's.

(require (only-in mlpack/core mlpack-version)
         (only-in racket/match match)
         (only-in racket/string string-join))

(provide body-of
         invalid
         mlpack-u16s
         reseal
         sealed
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
