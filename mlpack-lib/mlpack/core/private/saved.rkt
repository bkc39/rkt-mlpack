#lang racket/base

(require (only-in ffi/unsafe memcpy)
         (only-in "array.rkt"
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-dtype
                  host-matrix-memory
                  host-matrix-rows
                  host-matrix?
                  host-vector-dtype
                  host-vector-length
                  host-vector-memory
                  host-vector?)
         (only-in "bounded-format.rkt" bounded-format)
         (only-in "exn.rkt" exn:fail:mlpack? raise-mlpack))

(provide boolean-codec
         (struct-out codec)
         count-codec
         current-where
         (struct-out cursor)
         cursor-rest
         cursor-take!
         float64-matrix-codec
         float64-vector-codec
         flonum-codec
         int64-matrix-codec
         int64-vector-codec
         integer-codec
         list-of-codec
         none-codec
         or-false-codec
         pair-of-codec
         raise-expected
         raise-invalid
         raise-problem
         real-codec
         string-codec
         symbol-codec
         unbacked-count-max
         vector-of-codec)

;; check raises for a value it refuses; write and read are each other's inverse.
(struct codec (expected least check write read))

(struct cursor (bytes [position #:mutable]))

(define current-where (make-parameter #f))

(define (raise-invalid who message . args)
  (raise-mlpack who "the model is not valid: ~a" (apply bounded-format message args)))

(define (raise-problem who message . args)
  (define detail (apply bounded-format message args))
  (if (current-where)
      (raise-invalid who "~a: ~a" (current-where) detail)
      (raise-invalid who "~a" detail)))

(define (raise-expected who where expected v)
  (raise-mlpack who "~a: expected ~a, got ~e" where expected v))

(define (cursor-rest in)
  (- (bytes-length (cursor-bytes in)) (cursor-position in)))

(define (cursor-take! who in n)
  (unless (<= n (cursor-rest in))
    (raise-invalid who "it ends early"))
  (define start (cursor-position in))
  (set-cursor-position! in (+ start n))
  (subbytes (cursor-bytes in) start (+ start n)))

(define (simple expected least ok? write read)
  (codec expected
         least
         (lambda (who where v)
           (unless (ok? v)
             (raise-expected who where expected v)))
         write
         read))

(define (valid? c who v)
  (with-handlers ([exn:fail:mlpack? (lambda (_) #f)])
    ((codec-check c) who "" v)
    #t))

(define (read-u8 who in)
  (bytes-ref (cursor-take! who in 1) 0))

(define (write-u8 n out)
  (write-byte n out))

(define count-max (sub1 (expt 2 63)))

;; A count no bytes stand behind is at most this, so that a forged one cannot make endless work.
(define unbacked-count-max (expt 2 24))

(define (write-count n out)
  (write-bytes (integer->integer-bytes n 8 #f #f) out))

(define (read-count who in)
  (define n (integer-bytes->integer (cursor-take! who in 8) #f #f))
  (when (> n count-max)
    (raise-invalid who "a count of ~a is too large" n))
  n)

(define count-codec
  (simple "an exact integer of at least 0"
          8
          (lambda (v) (and (exact-integer? v) (<= 0 v count-max)))
          (lambda (_who v out) (write-count v out))
          read-count))

(define flonum-codec
  (simple "a flonum"
          8
          flonum?
          (lambda (_who v out) (write-bytes (real->floating-point-bytes v 8 #f) out))
          (lambda (who in) (floating-point-bytes->real (cursor-take! who in 8) #f))))

(define boolean-codec
  (simple "a boolean"
          1
          boolean?
          (lambda (_who v out) (write-u8 (if v 1 0) out))
          (lambda (who in)
            (define n (read-u8 who in))
            (case n
              [(0) #f]
              [(1) #t]
              [else (raise-invalid who "a boolean of ~a" n)]))))

;; Little-endian bytes of n >= 0, the last one not 0.
(define (magnitude->bytes n)
  (define size (quotient (+ (integer-length n) 7) 8))
  (define out (make-bytes size))
  (let fill ([n n]
             [start 0]
             [size size])
    (cond
      [(<= size 8)
       (for ([i (in-range size)])
         (bytes-set! out (+ start i) (bitwise-and (arithmetic-shift n (* -8 i)) 255)))]
      [else
       (define low (quotient size 2))
       (fill (bitwise-bit-field n 0 (* 8 low)) start low)
       (fill (arithmetic-shift n (* -8 low)) (+ start low) (- size low))]))
  out)

(define (bytes->magnitude b start end)
  (cond
    [(<= (- end start) 8)
     (for/fold ([n 0]) ([i (in-range (sub1 end) (sub1 start) -1)])
       (+ (arithmetic-shift n 8) (bytes-ref b i)))]
    [else
     (define middle (+ start (quotient (- end start) 2)))
     (+ (bytes->magnitude b start middle)
        (arithmetic-shift (bytes->magnitude b middle end) (* 8 (- middle start))))]))

(define (write-integer v out)
  (define magnitude (magnitude->bytes (abs v)))
  (write-u8 (if (negative? v) 1 0) out)
  (write-count (bytes-length magnitude) out)
  (write-bytes magnitude out))

;; Bringing a fraction to lowest terms, and printing an integer, take time in the
;; square of the length, so an exact real's integers are at most this many bytes.
(define exact-bytes-max 1024)

(define (long-exact? v)
  (and (exact? v)
       (> (max (integer-length (abs (numerator v))) (integer-length (denominator v)))
          (* 8 exact-bytes-max))))

(define (read-integer who in [most #f])
  (define (not-canonical)
    (raise-invalid who "an integer that is not canonical"))
  (define sign (read-u8 who in))
  (define n (read-count who in))
  (cond
    [(> sign 1) (not-canonical)]
    [(> n (cursor-rest in)) (not-canonical)]
    [(and most (> n most)) (raise-invalid who "an exact number of more than ~a bytes" most)]
    [(and (= sign 1) (zero? n)) (not-canonical)]
    [else
     (define b (cursor-take! who in n))
     (unless (or (zero? n) (positive? (bytes-ref b (sub1 n))))
       (not-canonical))
     (define magnitude (bytes->magnitude b 0 n))
     (if (= sign 1)
         (- magnitude)
         magnitude)]))

(define integer-codec
  (simple "an exact integer"
          1
          exact-integer?
          (lambda (_who v out) (write-integer v out))
          read-integer))

(define real-codec
  (codec "a real number"
         1
         (lambda (who where v)
           (unless (real? v)
             (raise-expected who where "a real number" v))
           (when (long-exact? v)
             (raise-mlpack who
                           "~a: an exact number of more than ~a bytes cannot be saved"
                           where
                           exact-bytes-max)))
         (lambda (_who v out)
           (cond
             [(flonum? v)
              (write-u8 0 out)
              (write-bytes (real->floating-point-bytes v 8 #f) out)]
             [(exact-integer? v)
              (write-u8 1 out)
              (write-integer v out)]
             [else
              (write-u8 2 out)
              (write-integer (numerator v) out)
              (write-integer (denominator v) out)]))
         (lambda (who in)
           (define (not-canonical)
             (raise-invalid who "a real that is not canonical"))
           (case (read-u8 who in)
             [(0) ((codec-read flonum-codec) who in)]
             [(1) (read-integer who in exact-bytes-max)]
             [(2)
              (define top (read-integer who in exact-bytes-max))
              (define bottom (read-integer who in exact-bytes-max))
              (if (and (>= bottom 2) (= (gcd top bottom) 1))
                  (/ top bottom)
                  (not-canonical))]
             [else (not-canonical)]))))

(define (read-string who in)
  (define n (read-count who in))
  (define b (cursor-take! who in n))
  (string->immutable-string
   (with-handlers ([exn:fail:contract? (lambda (_) (raise-invalid who "a string that is not UTF-8"))])
     (bytes->string/utf-8 b))))

(define (write-string* v out)
  (define b (string->bytes/utf-8 v))
  (write-count (bytes-length b) out)
  (write-bytes b out))

(define string-codec
  (simple "a string"
          8
          (lambda (v) (and (string? v) (immutable? v)))
          (lambda (_who v out) (write-string* v out))
          read-string))

(define symbol-codec
  (simple "an interned symbol"
          8
          (lambda (v) (and (symbol? v) (symbol-interned? v)))
          (lambda (_who v out) (write-string* (symbol->string v) out))
          (lambda (who in) (string->symbol (read-string who in)))))

(define none-codec (simple "#f" 0 not void (lambda (_who _in) #f)))

(define (memory->bytes memory n)
  (define b (make-bytes (* 8 n)))
  (memcpy b memory (* 8 n))
  b)

(define (bytes->memory! memory b)
  (memcpy memory b (bytes-length b)))

(define (vector-codec dtype expected)
  (simple expected
          8
          (lambda (v) (and (host-vector? v) (eq? (host-vector-dtype v) dtype)))
          (lambda (_who v out)
            (write-count (host-vector-length v) out)
            (write-bytes (memory->bytes (host-vector-memory v) (host-vector-length v)) out))
          (lambda (who in)
            (define n (read-count who in))
            (define b (cursor-take! who in (* 8 n)))
            (define v (blank-vector n dtype))
            (bytes->memory! (host-vector-memory v) b)
            v)))

(define (shape-backed? rows cols)
  (or (positive? (* rows cols)) (and (<= rows unbacked-count-max) (<= cols unbacked-count-max))))

(define (matrix-codec dtype expected)
  (simple expected
          16
          (lambda (v)
            (and (host-matrix? v)
                 (eq? (host-matrix-dtype v) dtype)
                 (shape-backed? (host-matrix-rows v) (host-matrix-cols v))))
          (lambda (_who v out)
            (define rows (host-matrix-rows v))
            (define cols (host-matrix-cols v))
            (write-count rows out)
            (write-count cols out)
            (write-bytes (memory->bytes (host-matrix-memory v) (* rows cols)) out))
          (lambda (who in)
            (define rows (read-count who in))
            (define cols (read-count who in))
            (unless (shape-backed? rows cols)
              (raise-invalid who "a matrix of ~a by ~a" rows cols))
            (define b (cursor-take! who in (* 8 rows cols)))
            (define m (blank-matrix rows cols dtype))
            (bytes->memory! (host-matrix-memory m) b)
            m)))

(define float64-vector-codec (vector-codec 'float64 "a float64 host-vector"))
(define int64-vector-codec (vector-codec 'int64 "an int64 host-vector"))
(define float64-matrix-codec (matrix-codec 'float64 "a float64 host-matrix"))
(define int64-matrix-codec (matrix-codec 'int64 "an int64 host-matrix"))

(define (or-false-codec element)
  (define expected (string-append "#f or " (codec-expected element)))
  (codec expected
         1
         (lambda (who where v)
           (unless (or (not v) (valid? element who v))
             (raise-expected who where expected v)))
         (lambda (who v out)
           (write-u8 (if v 1 0) out)
           (when v
             ((codec-write element) who v out)))
         (lambda (who in)
           (define tag (read-u8 who in))
           (case tag
             [(0) #f]
             [(1) ((codec-read element) who in)]
             [else (raise-invalid who "a tag of ~a" tag)]))))

(define (check-least maker element)
  (unless (positive? (codec-least element))
    (raise-argument-error maker "a codec whose least size is at least 1" element)))

(define (sequence-codec maker element kind? ->list list-> name)
  (check-least maker element)
  (define expected (string-append name (codec-expected element)))
  (codec expected
         8
         (lambda (who where v)
           (unless (and (kind? v)
                        (for/and ([e (in-list (->list v))])
                          (valid? element who e)))
             (raise-expected who where expected v)))
         (lambda (who v out)
           (define elements (->list v))
           (write-count (length elements) out)
           (for ([e (in-list elements)])
             ((codec-write element) who e out)))
         (lambda (who in)
           (define n (read-count who in))
           (unless (<= (* n (codec-least element)) (cursor-rest in))
             (raise-invalid who "it ends early"))
           (list-> (for/list ([_ (in-range n)])
                     ((codec-read element) who in))))))

(define (vector-of-codec element)
  (sequence-codec 'vector-of-codec element vector? vector->list list->vector "a vector of "))

(define (list-of-codec element)
  (sequence-codec 'list-of-codec element list? values values "a list of "))

(define (pair-of-codec first second)
  (define expected
    (string-append "a pair of " (codec-expected first) " and " (codec-expected second)))
  (codec expected
         (+ (codec-least first) (codec-least second))
         (lambda (who where v)
           (unless (and (pair? v) (valid? first who (car v)) (valid? second who (cdr v)))
             (raise-expected who where expected v)))
         (lambda (who v out)
           ((codec-write first) who (car v) out)
           ((codec-write second) who (cdr v) out))
         (lambda (who in)
           (define a ((codec-read first) who in))
           (cons a ((codec-read second) who in)))))
