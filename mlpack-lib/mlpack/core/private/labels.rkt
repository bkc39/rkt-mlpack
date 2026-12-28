#lang racket/base

(require (only-in racket/list argmax range remove-duplicates)
         (only-in "array.rkt"
                  host-matrix-cols
                  host-matrix-ref
                  host-matrix-rows
                  host-vector->list
                  host-vector?
                  list->host-vector)
         (only-in "bounded-format.rkt" bounded-format)
         (only-in "exn.rkt" raise-mlpack)
         (only-in "saved.rkt"
                  boolean-codec
                  codec
                  codec-least
                  codec-read
                  codec-write
                  count-codec
                  cursor-rest
                  cursor-take!
                  integer-codec
                  raise-expected
                  raise-invalid
                  raise-problem
                  string-codec
                  symbol-codec))

(provide decode-labels
         encode-labels
         labels-classes
         labels->codes
         labels-codec
         labels-codes
         labels-problem
         labels-vector?
         shares->labels)

(struct labels (classes codes vector?))

(define (labels-problem v)
  (and (not (labels? v)) (bounded-format "labels: expected a fit's labels, got ~e" v)))

(define (interned-symbol? v)
  (and (symbol? v) (symbol-interned? v)))

(define (order-of given)
  (define (all? kind?)
    (and (pair? given) (list? given) (andmap kind? given)))
  (cond
    [(all? exact-integer?) <]
    [(all? string?) string<?]
    [(all? interned-symbol?) symbol<?]
    [else #f]))

(define (immutable label)
  (if (string? label)
      (string->immutable-string label)
      label))

(define (encode-labels who y rows)
  (define given
    (if (host-vector? y)
        (host-vector->list y)
        y))
  (define before?
    (or (order-of given)
        (raise-mlpack who
                      (string-append "y: expected an int64 host-vector, or a list of exact integers, "
                                     "strings or symbols, got ~e")
                      y)))
  (unless (= (length given) rows)
    (raise-mlpack who "y: expected ~a elements, got ~a" rows (length given)))
  (define classes (sort (remove-duplicates (map immutable given)) before?))
  (define places
    (for/hash ([class (in-list classes)]
               [place (in-naturals)])
      (values class place)))
  (labels classes
          (for/vector #:length rows
                      ([label (in-list given)])
            (hash-ref places label))
          (host-vector? y)))

(define (decode-labels fitted codes)
  (define classes (list->vector (labels-classes fitted)))
  (define decoded
    (for/list ([code (in-list codes)])
      (vector-ref classes code)))
  (if (labels-vector? fitted)
      (list->host-vector decoded #:dtype 'int64)
      decoded))

(define (labels->codes fitted)
  (list->host-vector (vector->list (labels-codes fitted)) #:dtype 'int64))

(define (shares->labels fitted shares)
  (define places (range (host-matrix-cols shares)))
  (decode-labels fitted
                 (for/list ([row (in-range (host-matrix-rows shares))])
                   (argmax (lambda (place) (host-matrix-ref shares row place)) places))))

;; Class kinds 0, 1 and 2: exact integers, strings and symbols.
(define class-saved?
  (vector exact-integer? (lambda (c) (and (string? c) (immutable? c))) interned-symbol?))
(define class-codecs (vector integer-codec string-codec symbol-codec))
(define class-orders (vector < string<? symbol<?))

(define (class-kind classes)
  (and (pair? classes)
       (list? classes)
       (for/first ([kind (in-range 3)]
                   #:when (andmap (vector-ref class-saved? kind) classes))
         kind)))

(define (sorted? kind classes)
  (define before? (vector-ref class-orders kind))
  (for/and ([a (in-list classes)]
            [b (in-list (cdr classes))])
    (before? a b)))

(define (int64? n)
  (<= (- (expt 2 63)) n (sub1 (expt 2 63))))

(define (check-labels who where v)
  (define kind (and (labels? v) (boolean? (labels-vector? v)) (class-kind (labels-classes v))))
  (cond
    [(not kind) (raise-expected who where "labels" v)]
    [(and (labels-vector? v) (zero? kind) (not (andmap int64? (labels-classes v))))
     (raise-expected who where "labels" v)]
    [(not (sorted? kind (labels-classes v)))
     (raise-mlpack who "~a: the classes are not sorted and distinct" where)]
    [(and (labels-vector? v) (positive? kind))
     (raise-mlpack who "~a: vector labels must be integers" where)]
    [else (void)]))

(define (write-labels who v out)
  (define classes (labels-classes v))
  (define kind (class-kind classes))
  (write-byte kind out)
  ((codec-write boolean-codec) who (labels-vector? v) out)
  ((codec-write count-codec) who (length classes) out)
  (for ([class (in-list classes)])
    ((codec-write (vector-ref class-codecs kind)) who class out)))

(define (read-class-kind who in)
  (define kind (bytes-ref (cursor-take! who in 1) 0))
  (if (> kind 2)
      (raise-problem who "a class kind of ~a" kind)
      kind))

(define (classes-problem kind vector? classes)
  (cond
    [(and vector? (not (andmap int64? classes))) "a class does not fit an int64 vector"]
    [(not (sorted? kind classes)) "the classes are not sorted and distinct"]
    [else #f]))

(define (read-labels who in)
  (define kind (read-class-kind who in))
  (define vector? ((codec-read boolean-codec) who in))
  (define n ((codec-read count-codec) who in))
  (define class-codec (vector-ref class-codecs kind))
  (cond
    [(zero? n) (raise-problem who "no classes")]
    [(and vector? (positive? kind)) (raise-problem who "vector labels must be integers")]
    [(> (* n (codec-least class-codec)) (cursor-rest in)) (raise-invalid who "it ends early")]
    [else
     (define classes
       (for/list ([_ (in-range n)])
         ((codec-read class-codec) who in)))
     (define problem (classes-problem kind vector? classes))
     (if problem
         (raise-problem who "~a" problem)
         (labels classes (vector) vector?))]))

(define labels-codec (codec "labels" 1 check-labels write-labels read-labels))
