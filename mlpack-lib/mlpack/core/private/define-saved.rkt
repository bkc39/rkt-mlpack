#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/match match-define)
                     (only-in racket/string string-prefix?)
                     (only-in racket/struct-info
                              extract-struct-info
                              struct-auto-info-lists
                              struct-auto-info?
                              struct-info?)
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "exn.rkt" raise-mlpack)
         (only-in "saved.rkt"
                  boolean-codec
                  codec
                  codec-check
                  codec-least
                  codec-read
                  codec-write
                  count-codec
                  current-where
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
                  real-codec
                  string-codec
                  symbol-codec
                  vector-of-codec))

(provide define-model-kind
         define-model-record
         (struct-out model-kind))

(struct model-kind (name predicate codec))

(define (record-codec name ok? make fields accessors codecs problem)
  (define expected (string-append (if (regexp-match? #rx"^[aeiou]" name) "an " "a ") name))
  (define (problem-of values)
    (and problem (apply problem values)))
  (codec expected
         (apply + (map codec-least codecs))
         (lambda (who where v)
           (unless (ok? v)
             (raise-expected who where expected v))
           (define values
             (for/list ([accessor (in-list accessors)])
               (accessor v)))
           (for ([field (in-list fields)]
                 [c (in-list codecs)]
                 [value (in-list values)])
             ((codec-check c) who (string-append where ": " field) value))
           (define message (problem-of values))
           (when message
             (raise-mlpack who "~a: ~a" where message)))
         (lambda (who v out)
           (for ([accessor (in-list accessors)]
                 [c (in-list codecs)])
             ((codec-write c) who (accessor v) out)))
         (lambda (who in)
           (define where (or (current-where) name))
           (define values
             (for/list ([field (in-list fields)]
                        [c (in-list codecs)])
               (parameterize ([current-where (string-append where ": " field)])
                 ((codec-read c) who in))))
           (define message (problem-of values))
           (when message
             (raise-invalid who "~a: ~a" where message))
           (apply make values))))

(begin-for-syntax
  (define-syntax-class type
    #:attributes (value)
    #:datum-literals (boolean codec
                              count
                              float64-matrix
                              float64-vector
                              flonum
                              int64-matrix
                              int64-vector
                              integer
                              list-of
                              none
                              or-false
                              pair-of
                              real
                              string
                              symbol
                              vector-of)
    (pattern (~and name
                   (~or* boolean
                         count
                         float64-matrix
                         float64-vector
                         flonum
                         int64-matrix
                         int64-vector
                         integer
                         none
                         real
                         string
                         symbol))
      #:with value (format-id #'here "~a-codec" #'name))
    (pattern (or-false t:type)
      #:with value #'(or-false-codec t.value))
    (pattern (vector-of t:type)
      #:with value #'(vector-of-codec t.value))
    (pattern (list-of t:type)
      #:with value #'(list-of-codec t.value))
    (pattern (pair-of a:type b:type)
      #:with value #'(pair-of-codec a.value b.value))
    (pattern (codec e:expr)
      #:with value #'e))

  (define-splicing-syntax-class maybe-problem
                                #:attributes (problem)
                                (pattern (~optional (~seq #:problem problem:expr))))

  (define-syntax-class field
    #:attributes (name type.value)
    (pattern [name:id type:type]))

  (define (field-names prefix accessors)
    (for/list ([accessor (in-list accessors)])
      (define name (symbol->string (syntax-e accessor)))
      (and (string-prefix? name prefix) (string->symbol (substring name (string-length prefix))))))

  (define (struct-parts who form struct-id declared)
    (define (not-a-struct)
      (raise-syntax-error who "expected a structure type" form struct-id))
    (define info (syntax-local-value struct-id (lambda () #f)))
    (unless (struct-info? info)
      (not-a-struct))
    (match-define (list descriptor make ok? accessors _ super) (extract-struct-info info))
    (define given-name (symbol->string (syntax-e struct-id)))
    (define own-name
      (and (identifier? descriptor)
           (regexp-replace #rx"^struct:" (symbol->string (syntax-e descriptor)) "")))
    (define names
      (and (andmap values accessors)
           (eq? super #t)
           (field-names (string-append given-name "-") (reverse accessors))))
    (define automatic
      (if (struct-auto-info? info)
          (field-names (string-append given-name "-") (car (struct-auto-info-lists info)))
          '()))
    (define given (map syntax-e declared))
    (cond
      [(and own-name (not (equal? own-name given-name)))
       (raise-syntax-error
        who
        (format "~a: expected the structure type's own name, ~a" given-name own-name)
        form)]
      [(not (equal? names given))
       (raise-syntax-error who (format "~a has the fields ~a, not ~a" given-name names given) form)]
      [(pair? automatic)
       (raise-syntax-error who (format "~a has the automatic fields ~a" given-name automatic) form)]
      [else (list make ok? (reverse accessors))]))

  (define (record-form who stx)
    (syntax-parse stx
      [(_ _:id struct-id:id options:maybe-problem field:field ...+)
       #:with (make ok? (accessor ...)) (struct-parts who stx #'struct-id (attribute field.name))
       #'((record-codec (symbol->string 'struct-id)
                        ok?
                        make
                        (list (symbol->string 'field.name) ...)
                        (list accessor ...)
                        (list field.type.value ...)
                        (~? options.problem #f))
          ok?)])))

(define-syntax-parse-rule (define-model-record id:id . _)
  #:with (record _) (record-form 'define-model-record this-syntax)
  (define id record))

(define-syntax-parse-rule (define-model-kind id:id struct-id:id . _)
  #:with (record ok?) (record-form 'define-model-kind this-syntax)
  (begin
    (provide id)
    (define id (model-kind (symbol->string 'struct-id) ok? record))))
