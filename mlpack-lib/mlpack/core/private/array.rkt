#lang racket/base

(require (only-in ffi/unsafe _double _int64 malloc ptr-ref ptr-set!)
         (only-in racket/flonum flvector-length for/flvector in-flvector)
         (only-in racket/match match)
         (only-in racket/math infinite?)
         (only-in "exn.rkt" raise-mlpack)
         (only-in "print.rkt" array-text))

(provide blank-matrix
         blank-vector
         flvector->host-matrix
         flvector->host-vector
         host-matrix->flvector
         host-matrix->list*
         host-matrix-cols
         host-matrix-memory
         host-matrix-ref
         host-matrix-rows
         host-matrix?
         host-vector->flvector
         host-vector->list
         host-vector-dtype
         host-vector-length
         host-vector-memory
         host-vector-ref
         host-vector?
         list*->host-matrix
         list->host-vector)

(define (element memory dtype i)
  (if (eq? dtype 'int64)
      (ptr-ref memory _int64 i)
      (ptr-ref memory _double i)))

;; 'atomic-interior memory is collected but never moved, so mlpack can read it
;; while Racket runs.
(define (elements-memory n)
  (malloc (* 8 (max n 1)) 'atomic-interior))

(struct host-matrix (rows cols memory)
  #:property prop:custom-write
  (lambda (m port _mode)
    (write-string (array-text 'host-matrix
                              'float64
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

(define (blank-matrix rows cols)
  (host-matrix rows cols (elements-memory (* rows cols))))

(define (blank-vector n dtype)
  (host-vector n dtype (elements-memory n)))

(define (cell m i j)
  (element (host-matrix-memory m) 'float64 (+ (* i (host-matrix-cols m)) j)))

(define (float-of who x place)
  (unless (real? x)
    (raise-mlpack who "expected a real number~a, got ~e" (place) x))
  (define f (real->double-flonum x))
  (when (and (infinite? f) (rational? x))
    (raise-mlpack who "~e~a does not fit a float64" x (place)))
  f)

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
  (for/list ([i (in-range (host-matrix-rows m))])
    (for/list ([j (in-range (host-matrix-cols m))])
      (cell m i j))))

(define (flvector->host-matrix xs rows cols)
  (define n (flvector-length xs))
  (unless (and (exact-positive-integer? rows) (exact-positive-integer? cols) (= n (* rows cols)))
    (raise-mlpack 'flvector->host-matrix "cannot shape ~a elements into ~e×~e" n rows cols))
  (define m (blank-matrix rows cols))
  (copy-in! (host-matrix-memory m) xs)
  m)

(define (host-matrix->flvector m)
  (copy-out (host-matrix-memory m) (* (host-matrix-rows m) (host-matrix-cols m))))

(define (inferred-dtype xs)
  (if (and (pair? xs) (andmap exact-integer? xs)) 'int64 'float64))

(define (list->host-vector xs #:dtype [dtype (inferred-dtype xs)])
  (define who 'list->host-vector)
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
       (ptr-set! memory _int64 i x)]
      [else (raise-mlpack who "expected a dtype of float64 or int64, got ~e" dtype)]))
  v)

(define (host-vector->list v)
  (for/list ([i (in-range (host-vector-length v))])
    (element (host-vector-memory v) (host-vector-dtype v) i)))

(define (flvector->host-vector xs)
  (define v (blank-vector (flvector-length xs) 'float64))
  (copy-in! (host-vector-memory v) xs)
  v)

(define (host-vector->flvector v)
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
  (check-index 'host-matrix-ref "a row" i (host-matrix-rows m))
  (check-index 'host-matrix-ref "a column" j (host-matrix-cols m))
  (cell m i j))

(define (host-vector-ref v i)
  (check-index 'host-vector-ref "an index" i (host-vector-length v))
  (element (host-vector-memory v) (host-vector-dtype v) i))
