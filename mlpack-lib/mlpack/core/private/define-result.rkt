#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list check-duplicates)
                     (only-in racket/match match-define)
                     (only-in racket/struct-info
                              extract-struct-info
                              prop:struct-field-info
                              prop:struct-info
                              struct-field-info-list)
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in racket/match prop:match-expander)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "hyperparameters.rkt" key->keyword))

(provide define-result)

(begin-for-syntax
  (define (keywords-expected accessors)
    (format "expected a keyword from ~s" (map car accessors)))

  (define-splicing-syntax-class
   (argument accessors misplaced)
   #:description #f
   #:commit
   #:attributes (keyword accessor pattern)
   (pattern (~seq keyword (~optional (~and given (~not _:keyword))))
     #:do [(define key (syntax-e #'keyword)) (define entry (and (keyword? key) (assq key accessors)))]
     #:fail-when (and (not (keyword? key)) #'keyword) misplaced
     #:fail-when (and (not entry) #'keyword) (keywords-expected accessors)
     #:with accessor (cdr entry)
     #:with
     own-name
     (datum->syntax #'keyword (string->symbol (keyword->string key)) #'keyword #'keyword)
     #:with pattern #'(~? given own-name)))

  (define (by-keyword stx result? accessors misplaced)
    (syntax-parse stx
      [(_ (~var a (argument accessors misplaced)) ...)
       #:fail-when (check-duplicates (attribute a.keyword) eq? #:key syntax-e) "duplicate keyword"
       #`(? #,result? (app a.accessor a.pattern) ...)]))

  (struct keyword-pattern (result? accessors)
    #:property prop:match-expander
    (lambda (self stx)
      (define accessors (keyword-pattern-accessors self))
      (by-keyword stx (keyword-pattern-result? self) accessors (keywords-expected accessors)))
    #:property prop:procedure
    (lambda (_ stx)
      (raise-syntax-error #f "only a match pattern: a result comes from a fit or a saved model" stx)))

  (define-syntax-class by-position
    (pattern (_ (~not _:keyword) ...+))
    (pattern (_ . rest)
      #:when (not (syntax->list #'rest))))

  (define (as-struct self stx)
    (define struct-id (struct-pattern-struct-id self))
    (syntax-parse stx
      [_:id struct-id]
      [(_ . arguments) (datum->syntax stx (cons struct-id #'arguments) stx stx)]))

  (define (info self)
    (syntax-local-value (struct-pattern-struct-id self)))

  ;; struct-out exports the constructor that the information names, so it is the
  ;; exported name and not the struct's own, which stays in its module.
  (struct struct-pattern (id struct-id result? accessors)
    #:property prop:struct-info
    (lambda (self)
      (match-define (list* descriptor _ parts) (extract-struct-info (info self)))
      (list* descriptor (struct-pattern-id self) parts))
    #:property prop:struct-field-info
    (lambda (self) (struct-field-info-list (info self)))
    #:property prop:procedure
    as-struct
    #:property prop:match-expander
    (lambda (self stx)
      (syntax-parse stx
        [_:by-position (as-struct self stx)]
        [_
         (by-keyword stx
                     (struct-pattern-result? self)
                     (struct-pattern-accessors self)
                     "expected patterns by position or by keyword, not both")])))

  (define-syntax-class (accessed result)
    #:attributes (accessor entry)
    (pattern name:id
      #:with accessor (format-id result "~a-~a" result #'name)
      #:with keyword (key->keyword #'name)
      #:with entry #'(cons 'keyword (quote-syntax accessor))))

  (define-splicing-syntax-class
   (exposed id result fields)
   #:attributes (value (export 1))
   (pattern (~seq #:public ((~var name (accessed result)) ...+))
     #:fail-when (check-duplicate-identifier (attribute name)) "duplicate accessor"
     #:with result? (format-id result "~a?" result)
     #:with value #'(keyword-pattern (quote-syntax result?) (list name.entry ...))
     #:with (export ...) #'(result? name.accessor ...))
   (pattern (~seq)
     #:with result? (format-id result "~a?" result)
     #:with ((~var name (accessed result)) ...) fields
     #:with value #`(struct-pattern (quote-syntax #,id)
                                    (quote-syntax #,result)
                                    (quote-syntax result?)
                                    (list name.entry ...))
     #:with (export ...) #`((except-out (struct-out #,result) #,result)))))

(define-syntax-parse-rule (define-result result:id
                                         (field:id ...+)
                                         (~var names (exposed #'pattern #'result #'(field ...))))
  (begin
    (struct result (field ...))
    (define-syntax pattern names.value)
    (provide names.export ...
             (rename-out (pattern result)))))
