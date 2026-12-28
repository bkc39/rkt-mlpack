#lang racket/base

(require (only-in ffi/unsafe _double ptr-ref)
         (only-in racket/flonum fl<)
         (only-in racket/string string-join)
         (only-in racket/symbol symbol->immutable-string)
         (only-in "array.rkt"
                  check-float64
                  host-matrix-cols
                  host-matrix-dtype
                  host-matrix-memory
                  host-matrix-ref
                  host-matrix-rows
                  host-matrix?
                  host-vector->list
                  host-vector-dtype
                  host-vector-length
                  host-vector?)
         (only-in "bounded-format.rkt" bounded-format)
         (only-in "exn.rkt" raise-mlpack))

(provide all-finite?
         check-boolean
         check-bytes
         check-columns
         check-count
         check-finite
         check-finite-matrix
         check-float64-vector
         check-fraction
         check-length
         check-matrix
         check-nonnegative
         check-path
         check-positive
         check-result
         check-width
         choice-code
         choice-problem
         count-problem
         float64-matrix?
         float64-vector?
         flonum-problem
         shares-problem
         shown)

(define int64-max (sub1 (expt 2 63)))

(define (count-problem key v #:least [least 1] #:most [most int64-max])
  (cond
    [(and (exact-integer? v) (<= least v most)) #f]
    [else
     (define range
       (if (= most int64-max)
           (format "of at least ~a" least)
           (format "from ~a to ~a" least most)))
     (bounded-format "~a: expected an exact integer ~a, got ~e" key range v)]))

(define (check-count who key v #:least [least 1] #:most [most int64-max])
  (define problem (count-problem key v #:least least #:most most))
  (when problem
    (raise-mlpack who "~a" problem)))

(define (flonum-problem key v)
  (and (not (flonum? v)) (bounded-format "~a: expected a flonum, got ~e" key v)))

(define (check-boolean who key v)
  (unless (boolean? v)
    (raise-mlpack who "~a: expected a boolean, got ~e" key v)))

(define (check-bytes who key v)
  (unless (bytes? v)
    (raise-mlpack who "~a: expected a byte string, got ~e" key v)))

(define (check-path who key v)
  (unless (path-string? v)
    (raise-mlpack who "~a: expected a path or string, got ~e" key v)))

(define (check-finite who key v)
  (unless (and (real? v) (< -inf.0 (real->double-flonum v) +inf.0))
    (raise-mlpack who "~a: expected a finite real, got ~e" key v)))

(define (check-nonnegative who key v)
  (unless (and (real? v) (<= 0 v) (< (real->double-flonum v) +inf.0))
    (raise-mlpack who "~a: expected a finite real of at least 0, got ~e" key v)))

(define (check-positive who key v)
  (unless (and (real? v) (< 0.0 (real->double-flonum v) +inf.0))
    (raise-mlpack who "~a: expected a finite real of more than 0, got ~e" key v)))

(define (check-fraction who key v)
  (unless (and (real? v) (<= 0 v 1))
    (raise-mlpack who "~a: expected a real from 0 to 1, got ~e" key v)))

(define (check-result who kind expected? v)
  (unless (expected? v)
    (raise-mlpack who
                  "result: expected ~a ~a, got ~e"
                  (if (regexp-match? #rx"^[aeiou]" (symbol->string kind)) "an" "a")
                  kind
                  v)))

(define (float64-vector? v)
  (and (host-vector? v) (eq? (host-vector-dtype v) 'float64)))

(define (float64-matrix? v)
  (and (host-matrix? v) (eq? (host-matrix-dtype v) 'float64)))

(define (all-finite? m)
  (define memory (host-matrix-memory m))
  (for/and ([i (in-range (* (host-matrix-rows m) (host-matrix-cols m)))])
    (fl< -inf.0 (ptr-ref memory _double i) +inf.0)))

(define (shares-problem key v tolerance)
  (define shares (host-vector->list v))
  (define (problem-where wrong? expected)
    (for/first ([share (in-list shares)]
                [place (in-naturals)]
                #:when (wrong? share))
      (format "~a: expected ~a, got ~a at element ~a" key expected share place)))
  (cond
    [(problem-where (lambda (share) (not (rational? share))) "finite values")]
    [(problem-where negative? "values of at least 0")]
    [else
     (define sum (apply + shares))
     (and (> (abs (- sum 1.0)) tolerance) (format "~a: expected a sum of 1, got ~a" key sum))]))

(define (check-float64-vector who key v)
  (unless (float64-vector? v)
    (raise-mlpack who "~a: expected a float64 host-vector, got ~e" key v)))

(define (check-length who key v n)
  (unless (host-vector? v)
    (raise-mlpack who "~a: expected a host-vector, got ~e" key v))
  (unless (= (host-vector-length v) n)
    (raise-mlpack who "~a: expected ~a elements, got ~a" key n (host-vector-length v))))

(define (check-matrix who key v)
  (unless (host-matrix? v)
    (raise-mlpack who "~a: expected a host-matrix, got ~e" key v))
  (check-float64 who (format "~a: " key) v))

(define (check-finite-matrix who key m)
  (for* ([row (in-range (host-matrix-rows m))]
         [column (in-range (host-matrix-cols m))])
    (define v (host-matrix-ref m row column))
    (unless (< -inf.0 v +inf.0)
      (raise-mlpack who "~a: expected finite values, got ~a at row ~a, column ~a" key v row column))))

(define (check-columns who key m other-key other)
  (check-matrix who key m)
  (check-matrix who other-key other)
  (unless (= (host-matrix-cols m) (host-matrix-cols other))
    (raise-mlpack who
                  "~a: expected the ~a columns of ~a, got ~a"
                  key
                  (host-matrix-cols other)
                  other-key
                  (host-matrix-cols m))))

(define (check-width who key m cols)
  (check-matrix who key m)
  (unless (= (host-matrix-cols m) cols)
    (raise-mlpack who "~a: expected ~a columns, got ~a" key cols (host-matrix-cols m))))

(define most-shown 256)

;; A symbol or string may come from a file. Printing a long one can cost hundreds
;; of times its length, and one with control characters would write them to a
;; terminal, so either is shown by its length alone.
(define (shown v [directive "~e"])
  (define text
    (cond
      [(symbol? v) (symbol->immutable-string v)]
      [(string? v) v]
      [else ""]))
  (define plain?
    (and (<= (string-length text) most-shown)
         (for/and ([c (in-string text)])
           (or (char-graphic? c) (char=? c #\space)))))
  (if plain?
      (bounded-format directive v)
      (format "a ~a of ~a characters" (if (symbol? v) "symbol" "string") (string-length text))))

(define (choice-problem key codes v)
  (format "~a: expected one of ~a, got ~a"
          key
          (string-join (sort (map symbol->string (hash-keys codes)) string<?) ", ")
          (shown v)))

(define (choice-code who key codes v)
  (hash-ref codes v (lambda () (raise-mlpack who "~a" (choice-problem key codes v)))))
