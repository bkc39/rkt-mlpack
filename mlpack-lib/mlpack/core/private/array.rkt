#lang racket/base

(require (only-in ffi/unsafe _double _int64 malloc memcpy memset ptr-ref ptr-set!)
         (only-in racket/flonum flvector-length flvector? for/flvector in-flvector)
         (only-in racket/match match)
         (only-in racket/math infinite?)
         (only-in "exn.rkt" raise-mlpack)
         (only-in "print.rkt" array-text))

(provide blank-matrix
         blank-vector
         check-float64
         column->vector
         copy-matrix
         float-of
         flvector->host-matrix
         flvector->host-vector
         host-matrix->flvector
         host-matrix->list*
         host-matrix-cols
         host-matrix-dtype
         host-matrix-memory
         host-matrix-ref
         host-matrix-rows
         host-matrix?
         host-vector->flvector
         host-vector->float64
         host-vector->list
         host-vector-dtype
         host-vector-length
         host-vector-memory
         host-vector-ref
         host-vector?
         list*->host-matrix
         list->host-vector
         matrix-left-columns
         matrix-prefix
         matrix-transpose
         vector->column
         vector-prefix
         vector-slice)

(define (element memory dtype i)
  (if (eq? dtype 'int64)
      (ptr-ref memory _int64 i)
      (ptr-ref memory _double i)))

(define large-bytes (expt 2 20))

;; mlpack reads and writes this memory while Racket runs, so it must stay where it is.
;; Racket CS 9.3 moves a fresh 'atomic-interior block of 2 MiB or more at the next
;; collection, unless a small one was made since the last (#87).
(define (elements-memory n)
  (define bytes (* 8 (max n 1)))
  (define memory (malloc bytes 'atomic-interior))
  (when (>= bytes large-bytes)
    (malloc 8 'atomic-interior))
  (memset memory 0 bytes)
  memory)

(struct host-matrix (rows cols dtype memory)
  #:property prop:custom-write
  (lambda (m port _mode)
    (write-string (array-text 'host-matrix
                              (host-matrix-dtype m)
                              (list (host-matrix-rows m) (host-matrix-cols m))
                              (lambda (i j) (cell m i j)))
                  port)))

(struct host-vector (length dtype memory)
  #:property prop:custom-write
  (lambda (v port _mode)
    (define dtype (host-vector-dtype v))
    (write-string (array-text 'host-vector
                              dtype
                              (list (host-vector-length v))
                              (lambda (i) (element (host-vector-memory v) dtype i)))
                  port)))

(define (blank-matrix rows cols [dtype 'float64])
  (host-matrix rows cols dtype (elements-memory (* rows cols))))

(define (blank-vector n dtype)
  (host-vector n dtype (elements-memory n)))

(define (matrix-prefix m rows)
  (define prefix (blank-matrix rows (host-matrix-cols m) (host-matrix-dtype m)))
  (memcpy (host-matrix-memory prefix) (host-matrix-memory m) (* 8 rows (host-matrix-cols m)))
  prefix)

(define (matrix-left-columns m cols)
  (define left (blank-matrix (host-matrix-rows m) cols (host-matrix-dtype m)))
  (for ([row (in-range (host-matrix-rows m))])
    (memcpy (host-matrix-memory left)
            (* cols row)
            (host-matrix-memory m)
            (* (host-matrix-cols m) row)
            cols
            _int64))
  left)

(define (matrix-transpose m)
  (define rows (host-matrix-rows m))
  (define cols (host-matrix-cols m))
  (define flipped (blank-matrix cols rows))
  (for* ([row (in-range rows)]
         [col (in-range cols)])
    (ptr-set! (host-matrix-memory flipped) _double (+ (* col rows) row) (host-matrix-ref m row col)))
  flipped)

(define (copy-matrix m)
  (matrix-prefix m (host-matrix-rows m)))

(define (host-vector->float64 v)
  (cond
    [(eq? (host-vector-dtype v) 'float64) v]
    [else
     (define converted (blank-vector (host-vector-length v) 'float64))
     (for ([i (in-range (host-vector-length v))])
       (ptr-set! (host-vector-memory converted)
                 _double
                 i
                 (real->double-flonum (ptr-ref (host-vector-memory v) _int64 i))))
     converted]))

(define (vector->column v)
  (host-matrix (host-vector-length v) 1 (host-vector-dtype v) (host-vector-memory v)))

(define (column->vector m)
  (host-vector (host-matrix-rows m) (host-matrix-dtype m) (host-matrix-memory m)))

(define (vector-slice v start n)
  (define slice (blank-vector n (host-vector-dtype v)))
  (memcpy (host-vector-memory slice) 0 (host-vector-memory v) start n _int64)
  slice)

(define (vector-prefix v n)
  (vector-slice v 0 n))

(define (cell m i j)
  (element (host-matrix-memory m) (host-matrix-dtype m) (+ (* i (host-matrix-cols m)) j)))

(define (check who ok? expected v)
  (unless ok?
    (raise-mlpack who "expected ~a, got ~e" expected v)))

(define (float-of who x place)
  (unless (real? x)
    (raise-mlpack who "expected a real number~a, got ~e" (place) x))
  (define f (real->double-flonum x))
  (when (and (infinite? f) (rational? x))
    (raise-mlpack who "~e~a does not fit a float64" x (place)))
  f)

(define (check-matrix who m)
  (check who (host-matrix? m) "a host-matrix" m))

(define (check-float64 who prefix m)
  (unless (eq? (host-matrix-dtype m) 'float64)
    (raise-mlpack who "~aexpected a float64 matrix, got ~a" prefix (host-matrix-dtype m))))

(define (check-vector who v)
  (check who (host-vector? v) "a host-vector" v))

(define (check-flvector who xs)
  (check who (flvector? xs) "a flvector" xs))

(define (int64? x)
  (and (exact-integer? x) (<= (- (expt 2 63)) x (sub1 (expt 2 63)))))

(define (row? v)
  (and (pair? v) (list? v)))

(define (width-of who rows)
  (match rows
    [(? list? (cons first-row _))
     #:when (andmap row? rows)
     (define cols (length first-row))
     (for ([row (in-list rows)]
           [i (in-naturals)])
       (unless (= (length row) cols)
         (raise-mlpack who "row ~a has length ~a, but row 0 has length ~a" i (length row) cols)))
     cols]
    [_ (raise-mlpack who "expected a list of rows with at least one row and column, got ~e" rows)]))

(define (list*->host-matrix rows)
  (define who 'list*->host-matrix)
  (define cols (width-of who rows))
  (define m (blank-matrix (length rows) cols))
  (define memory (host-matrix-memory m))
  (for ([row (in-list rows)]
        [i (in-naturals)])
    (for ([x (in-list row)]
          [j (in-naturals)])
      (define (place)
        (format " at row ~a, column ~a" i j))
      (ptr-set! memory _double (+ (* i cols) j) (float-of who x place))))
  m)

(define (host-matrix->list* m)
  (check-matrix 'host-matrix->list* m)
  (for/list ([i (in-range (host-matrix-rows m))])
    (for/list ([j (in-range (host-matrix-cols m))])
      (cell m i j))))

(define (flvector->host-matrix xs rows cols)
  (check-flvector 'flvector->host-matrix xs)
  (define n (flvector-length xs))
  (unless (and (exact-positive-integer? rows) (exact-positive-integer? cols) (= n (* rows cols)))
    (raise-mlpack 'flvector->host-matrix "cannot shape ~a elements into ~e×~e" n rows cols))
  (define m (blank-matrix rows cols))
  (copy-in! (host-matrix-memory m) xs)
  m)

(define (host-matrix->flvector m)
  (check-matrix 'host-matrix->flvector m)
  (check-float64 'host-matrix->flvector "" m)
  (copy-out (host-matrix-memory m) (* (host-matrix-rows m) (host-matrix-cols m))))

(define (inferred-dtype xs)
  (if (and (pair? xs) (list? xs) (andmap exact-integer? xs)) 'int64 'float64))

(define (list->host-vector xs #:dtype [dtype (inferred-dtype xs)])
  (define who 'list->host-vector)
  (check who (list? xs) "a list" xs)
  (check who (memq dtype '(float64 int64)) "a dtype of float64 or int64" dtype)
  (define v (blank-vector (length xs) dtype))
  (define memory (host-vector-memory v))
  (for ([x (in-list xs)]
        [i (in-naturals)])
    (define (place)
      (format " at index ~a" i))
    (case dtype
      [(float64) (ptr-set! memory _double i (float-of who x place))]
      [(int64)
       (unless (int64? x)
         (raise-mlpack who "expected an exact 64-bit integer~a, got ~e" (place) x))
       (ptr-set! memory _int64 i x)]))
  v)

(define (host-vector->list v)
  (check-vector 'host-vector->list v)
  (for/list ([i (in-range (host-vector-length v))])
    (element (host-vector-memory v) (host-vector-dtype v) i)))

(define (flvector->host-vector xs)
  (check-flvector 'flvector->host-vector xs)
  (define v (blank-vector (flvector-length xs) 'float64))
  (copy-in! (host-vector-memory v) xs)
  v)

(define (host-vector->flvector v)
  (check-vector 'host-vector->flvector v)
  (unless (eq? (host-vector-dtype v) 'float64)
    (raise-mlpack 'host-vector->flvector "expected a float64 vector, got ~a" (host-vector-dtype v)))
  (copy-out (host-vector-memory v) (host-vector-length v)))

(define (copy-in! memory xs)
  (for ([x (in-flvector xs)]
        [i (in-naturals)])
    (ptr-set! memory _double i x)))

(define (copy-out memory n)
  (for/flvector #:length n ([i (in-range n)]) (ptr-ref memory _double i)))

(define (check-index who axis i extent)
  (unless (and (exact-nonnegative-integer? i) (< i extent))
    (raise-mlpack who "expected ~a from 0 to ~a, got ~e" axis (sub1 extent) i)))

(define (host-matrix-ref m i j)
  (check-matrix 'host-matrix-ref m)
  (check-index 'host-matrix-ref "a row" i (host-matrix-rows m))
  (check-index 'host-matrix-ref "a column" j (host-matrix-cols m))
  (cell m i j))

(define (host-vector-ref v i)
  (check-vector 'host-vector-ref v)
  (check-index 'host-vector-ref "an index" i (host-vector-length v))
  (element (host-vector-memory v) (host-vector-dtype v) i))
