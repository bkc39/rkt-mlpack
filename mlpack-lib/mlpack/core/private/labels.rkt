#lang racket/base

(require (only-in racket/list remove-duplicates)
         (only-in "array.rkt" host-vector->list host-vector? list->host-vector)
         (only-in "exn.rkt" raise-mlpack))

(provide decode-labels
         encode-labels
         labels-classes
         labels-codes)

(struct labels (classes codes vector?))

(define (order-of given)
  (define (all? kind?)
    (and (pair? given) (list? given) (andmap kind? given)))
  (cond
    [(all? exact-integer?) <]
    [(all? string?) string<?]
    [(all? symbol?) symbol<?]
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
