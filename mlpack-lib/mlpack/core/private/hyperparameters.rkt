#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "bounded-format.rkt" written)
         (only-in "exn.rkt" raise-mlpack))

(provide (for-syntax key->keyword
                     table-id)
         absent
         define-hyperparameters
         given-hash)

(define absent (string->uninterned-symbol "absent"))

(define (given-hash keys arguments)
  (for/hasheq ([key (in-list keys)]
               [value (in-list arguments)]
               #:unless (eq? value absent))
    (values key value)))

(define (check-set who owner keys set)
  (unless (hash? set)
    (raise-mlpack who "params: expected a hash from ~a, got ~e" owner set))
  (for ([key (in-hash-keys set)])
    (unless (memq key keys)
      (raise-mlpack who "params: ~a has no parameter ~a" owner (written key))))
  (for ([key (in-list keys)])
    (unless (hash-has-key? set key)
      (raise-mlpack who "params: missing the ~a parameter ~s" owner key))))

(define (layered who owner keys base given)
  (check-set who owner keys base)
  (for/hasheq ([key (in-list keys)])
    (values key (hash-ref given key (lambda () (hash-ref base key))))))

(begin-for-syntax
  (define (key->keyword key)
    (string->keyword (symbol->string (syntax-e key))))

  (struct hyperparameter-table (procedure keys resolve)
    #:property prop:procedure
    (lambda (table stx)
      (syntax-parse stx
        [_:id (hyperparameter-table-procedure table)]
        [(_ argument ...)
         (datum->syntax stx
                        (cons (hyperparameter-table-procedure table) #'(argument ...))
                        stx
                        stx)])))

  (define-syntax-class table-id
    #:description "a hyperparameter table"
    #:attributes (keys resolve)
    (pattern id:id
      #:attr table (syntax-local-value #'id (lambda () #f))
      #:fail-unless (hyperparameter-table?
                     (attribute table)) "expected a table from define-hyperparameters"
      #:attr keys (hyperparameter-table-keys (attribute table))
      #:attr resolve (hyperparameter-table-resolve (attribute table))))

  (define-syntax-class hyperparameter
    #:description "a hyperparameter [key default]"
    #:attributes (key default keyword)
    (pattern [key:id default:expr]
      #:with keyword (key->keyword #'key))))

;; A default can use the keys before it.
(define-syntax-parse-rule (define-hyperparameters table:id
                            entry:hyperparameter ...+)
  #:with procedure (format-id #'table "~a/proc" #'table #:source #'table)
  (begin
    (define keys '(entry.key ...))
    (define (fill given)
      (let* ([entry.key (hash-ref given 'entry.key (lambda () entry.default))] ...)
        (hasheq (~@ 'entry.key entry.key) ...)))
    (define (resolve who base given)
      (if base
          (layered who 'table keys base given)
          (fill given)))
    (define procedure
      (let ([table (lambda ([base #f] (~@ entry.keyword [entry.key absent]) ...)
                     (resolve 'table base (given-hash keys (list entry.key ...))))])
        table))
    (define-syntax table
      (hyperparameter-table (quote-syntax procedure) '(entry.key ...) (quote-syntax resolve)))))
