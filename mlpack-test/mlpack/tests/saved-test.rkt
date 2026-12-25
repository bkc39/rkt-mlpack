#lang racket/base

(require (only-in ffi/unsafe _int64 ptr-set!)
         (only-in mlpack/core/private/array
                  blank-matrix
                  host-matrix->list*
                  host-matrix-cols
                  host-matrix-dtype
                  host-matrix-memory
                  host-matrix-rows
                  host-matrix?
                  host-vector->list
                  host-vector-dtype
                  host-vector?
                  list*->host-matrix
                  list->host-vector)
         (only-in mlpack/core/private/define-saved define-model-record)
         mlpack/core/private/saved
         (only-in racket/flonum fl/)
         (only-in racket/list last)
         rackunit
         (only-in "private/laws.rkt" check-refusals)
         (only-in "private/model-bytes.rkt" invalid))

(define who 'bytes->model)

(define (encode c v)
  (define out (open-output-bytes))
  ((codec-write c) who v out)
  (get-output-bytes out))

(define (decode c b)
  (define in (cursor b 0))
  (begin0 ((codec-read c) who in)
    (check-equal? (cursor-position in) (bytes-length b))))

(define (int64-matrix rows cols . ns)
  (define m (blank-matrix rows cols 'int64))
  (for ([n (in-list ns)]
        [i (in-naturals)])
    (ptr-set! (host-matrix-memory m) _int64 i n))
  m)

(define (->bits v)
  (cond
    [(flonum? v) (f64-bytes v)]
    [(host-vector? v) (list (host-vector-dtype v) (map ->bits (host-vector->list v)))]
    [(host-matrix? v)
     (list (host-matrix-dtype v)
           (host-matrix-rows v)
           (host-matrix-cols v)
           (map ->bits (apply append (host-matrix->list* v))))]
    [else v]))

(define (f64-bytes x)
  (real->floating-point-bytes x 8 #f))

(define nan-payload-1 (floating-point-bytes->real (bytes 1 0 0 0 0 0 #xF0 #x7F) #f))

(define edge-values
  (list
   (list count-codec 0 1 (sub1 (expt 2 63)))
   (list flonum-codec
         0.0
         -0.0
         +inf.0
         -inf.0
         +nan.0
         (fl/ 0.0 0.0)
         nan-payload-1
         5e-324
         1.7976931348623157e308)
   (list integer-codec 0 1 -1 255 -255 256 -256 (expt 2 64) (- (expt 2 64)) (- (expt 2 100)))
   (list real-codec 1/3 -7/2 3 0.5)
   (list string-codec "" "é" (string->immutable-string (make-string 300 #\x)))
   (list symbol-codec 'a '|two words|)
   (list float64-vector-codec (list->host-vector '() #:dtype 'float64) (list->host-vector '(-0.0)))
   (list int64-vector-codec (list->host-vector '() #:dtype 'int64) (list->host-vector '(-5)))
   (list float64-matrix-codec (blank-matrix 0 0) (list*->host-matrix '((2.5))))
   (list int64-matrix-codec (blank-matrix 0 0 'int64) (int64-matrix 1 1 -7))))

(struct edges (count flonum integer real string symbol fvector ivector fmatrix imatrix))

(define-model-record edges-codec
                     edges
                     [count count]
                     [flonum flonum]
                     [integer integer]
                     [real real]
                     [string string]
                     [symbol symbol]
                     [fvector float64-vector]
                     [ivector int64-vector]
                     [fmatrix float64-matrix]
                     [imatrix int64-matrix])

(test-case "every type's edge values come back bit for bit, alone and in a record"
  (for* ([row (in-list edge-values)]
         [v (in-list (cdr row))])
    (check-equal? (->bits (decode (car row) (encode (car row) v))) (->bits v)))
  (define widest (apply max (map (lambda (row) (length (cdr row))) edge-values)))
  (for ([i (in-range widest)])
    (define fields
      (for/list ([row (in-list edge-values)])
        (define vs (cdr row))
        (if (< i (length vs))
            (list-ref vs i)
            (last vs))))
    (define record (apply edges fields))
    (define b (encode edges-codec record))
    (check-equal? b
                  (apply bytes-append
                         (for/list ([row (in-list edge-values)]
                                    [v (in-list fields)])
                           (encode (car row) v))))
    (define back (decode edges-codec b))
    (for ([accessor (in-list (list edges-count
                                   edges-flonum
                                   edges-integer
                                   edges-real
                                   edges-string
                                   edges-symbol
                                   edges-fvector
                                   edges-ivector
                                   edges-fmatrix
                                   edges-imatrix))]
          [v (in-list fields)])
      (check-equal? (->bits (accessor back)) (->bits v)))))

(define zero7 #"\0\0\0\0\0\0\0")

(test-case "each type writes the bytes the format describes"
  (for ([row (in-list
              (list (list count-codec 1 (bytes-append #"\1" zero7))
                    (list flonum-codec 1.0 #"\0\0\0\0\0\0\360?")
                    (list boolean-codec #t #"\1")
                    (list boolean-codec #f #"\0")
                    (list integer-codec 0 (bytes-append #"\0\0" zero7))
                    (list integer-codec 255 (bytes-append #"\0\1" zero7 #"\377"))
                    (list integer-codec -256 #"\1\2\0\0\0\0\0\0\0\0\1")
                    (list real-codec 1/3 (bytes-append #"\2" #"\0\1" zero7 #"\1" #"\0\1" zero7 #"\3"))
                    (list real-codec 3 (bytes-append #"\1" #"\0\1" zero7 #"\3"))
                    (list real-codec 0.5 #"\0\0\0\0\0\0\0\340?")
                    (list string-codec "é" (bytes-append #"\2" zero7 #"\303\251"))
                    (list symbol-codec 'a (bytes-append #"\1" zero7 #"a"))
                    (list none-codec #f #"")
                    (list float64-vector-codec
                          (list->host-vector '(1.0))
                          (bytes-append #"\1" zero7 #"\0\0\0\0\0\0\360?"))
                    (list int64-vector-codec
                          (list->host-vector '(-1))
                          (bytes-append #"\1" zero7 #"\377\377\377\377\377\377\377\377"))
                    (list float64-matrix-codec
                          (list*->host-matrix '((1.0 2.0)))
                          (bytes-append #"\1" zero7 #"\2" zero7 #"\0\0\0\0\0\0\360?" zero7 #"@"))
                    (list int64-matrix-codec
                          (int64-matrix 1 1 3)
                          (bytes-append #"\1" zero7 #"\1" zero7 #"\3" zero7))
                    (list (or-false-codec count-codec) #f #"\0")
                    (list (or-false-codec count-codec) 1 (bytes-append #"\1\1" zero7))
                    (list (vector-of-codec count-codec)
                          (vector 1 2)
                          (bytes-append #"\2" zero7 #"\1" zero7 #"\2" zero7))
                    (list (list-of-codec boolean-codec) '(#t #f) (bytes-append #"\2" zero7 #"\1\0"))
                    (list (pair-of-codec count-codec boolean-codec)
                          '(1 . #t)
                          (bytes-append #"\1" zero7 #"\1"))))])
    (check-equal? (encode (car row) (cadr row)) (caddr row) (format "~e" (cadr row)))))

(test-case "bytes that are not canonical are refused"
  (check-refusals
   [(invalid "an integer that is not canonical")
    (decode integer-codec (bytes-append #"\0\2" zero7 #"\1\0"))]
   [(invalid "an integer that is not canonical") (decode integer-codec (bytes-append #"\1\0" zero7))]
   [(invalid "an integer that is not canonical") (decode integer-codec (bytes-append #"\2\0" zero7))]
   [(invalid "a real that is not canonical")
    (decode real-codec (bytes-append #"\2" #"\0\1" zero7 #"\2" #"\0\1" zero7 #"\4"))]
   [(invalid "a real that is not canonical")
    (decode real-codec (bytes-append #"\2" #"\0\1" zero7 #"\5" #"\0\1" zero7 #"\1"))]
   [(invalid "a boolean of 2") (decode boolean-codec #"\2")]
   [(invalid "a tag of 2") (decode (or-false-codec count-codec) #"\2")]
   [(invalid "a string that is not UTF-8") (decode string-codec (bytes-append #"\1" zero7 #"\377"))]
   [(invalid "a count of 9223372036854775808 is too large")
    (decode count-codec #"\0\0\0\0\0\0\0\200")]))

(define (within-64-mib thunk)
  (define custodian (make-custodian))
  (custodian-limit-memory custodian (* 64 1024 1024) custodian)
  (call-in-nested-thread thunk custodian))

(test-case "a count larger than the bytes left is refused within a small memory limit"
  (within-64-mib
   (lambda ()
     (check-refusals
      [(invalid "it ends early")
       (decode float64-vector-codec
               (bytes-append (integer->integer-bytes (sub1 (expt 2 62)) 8 #f #f) (make-bytes 8 0)))]
      [(invalid "it ends early")
       (decode (vector-of-codec (list-of-codec count-codec))
               (bytes-append (integer->integer-bytes (expt 2 62) 8 #f #f) (make-bytes 8 0)))]))))

(define (check-saving c v)
  ((codec-check c) 'model->bytes "kind: field" v))

(define (refused-saving expected v)
  (format "model->bytes: kind: field: expected ~a, got ~e" expected v))

(test-case "a value a type cannot hold is refused on saving"
  (define uninterned (string->uninterned-symbol "x"))
  (define unreadable (string->unreadable-symbol "x"))
  (define mutable (string #\a))
  (define int64s (list->host-vector '(1 2)))
  (check-refusals
   [(refused-saving "an interned symbol" uninterned) (check-saving symbol-codec uninterned)]
   [(refused-saving "an interned symbol" unreadable) (check-saving symbol-codec unreadable)]
   [(refused-saving "a string" mutable) (check-saving string-codec mutable)]
   [(refused-saving "a float64 host-vector" int64s) (check-saving float64-vector-codec int64s)]
   [(refused-saving "an exact integer of at least 0" 2.0) (check-saving count-codec 2.0)]))

(define-namespace-anchor here)

(define wrong-kind
  '(module wrong racket/base
     (require (only-in mlpack/cluster kmeans-result)
              (only-in mlpack/core/private/define-saved define-model-kind))
     (define-model-kind _kind
                        kmeans-result
                        [centroids float64-matrix]
                        [labels int64-vector]
                        [n-iter count])))

(test-case "a kind declares its structure type's fields, in order"
  (parameterize ([current-namespace (namespace-anchor->empty-namespace here)]
                 [error-print-source-location #f])
    (check-exn (lambda (e)
                 (and (exn:fail:syntax? e)
                      (equal? (exn-message e)
                              (string-append "define-model-kind: kmeans-result has the fields "
                                             "(centroids labels inertia n-iter), not "
                                             "(centroids labels n-iter)"))))
               (lambda ()
                 (namespace-require 'racket/base)
                 (expand wrong-kind)))))

(test-case "a sequence cannot be made of a type that takes no bytes"
  (check-exn exn:fail:contract? (lambda () (vector-of-codec none-codec)))
  (check-exn exn:fail:contract? (lambda () (list-of-codec none-codec))))

(define (expansion-message form)
  (parameterize ([current-namespace (namespace-anchor->empty-namespace here)]
                 [error-print-source-location #f])
    (with-handlers ([exn:fail:syntax? exn-message])
      (namespace-require 'racket/base)
      (expand form)
      'expanded)))

(define renamed-kind
  '(module renamed racket/base
     (require (rename-in (only-in mlpack/cluster kmeans-result) [kmeans-result kmeans-fitted])
              (only-in mlpack/core/private/define-saved define-model-kind))
     (define-model-kind _kind
                        kmeans-fitted
                        [centroids float64-matrix]
                        [labels int64-vector]
                        [inertia flonum]
                        [n-iter count])))

(define auto-kind
  '(module auto racket/base
     (require (only-in mlpack/core/private/define-saved define-model-kind))
     (define-struct _pair (left [right #:auto]))
     (define-model-kind _kind _pair [left count] [right count])))

(define pattern-only-kind
  '(module opaque racket/base
     (require (only-in mlpack/core/private/define-saved define-model-kind)
              (only-in mlpack/density kernel-density-result))
     (define-model-kind _kind kernel-density-result [n-samples-fit count])))

(test-case "a kind refuses a name that is only a pattern"
  (check-equal? (expansion-message pattern-only-kind) "define-model-kind: expected a structure type"))

(test-case "a kind names its structure type by the type's own name"
  (check-equal?
   (expansion-message renamed-kind)
   "define-model-kind: kmeans-fitted: expected the structure type's own name, kmeans-result"))

(test-case "a kind's structure type has no automatic field"
  (check-equal? (expansion-message auto-kind)
                "define-model-kind: _pair has the automatic fields (right)"))

(test-case "a matrix with no cells is saved only when each side is within what bytes stand behind"
  (define wide (blank-matrix (add1 (expt 2 24)) 0))
  (check-refusals [(refused-saving "a float64 host-matrix" wide)
                   (check-saving float64-matrix-codec wide)])
  (check-not-exn (lambda () (check-saving float64-matrix-codec (blank-matrix (expt 2 24) 0)))))
