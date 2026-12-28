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
         (only-in "exn.rkt" problem-guard)
         (only-in "hyperparameters.rkt" key->keyword)
         (only-in "let-result.rkt" prop:accessors))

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
    (lambda (self stx) (expand-keywords self stx))
    #:property prop:procedure
    (lambda (_ stx)
      (raise-syntax-error #f "only a match pattern: a result comes from a fit or a saved model" stx)))

  (define (expand-keywords self stx)
    (match-define (keyword-pattern result? accessors) self)
    (by-keyword stx result? accessors (keywords-expected accessors)))

  (define-syntax-class by-position
    (pattern (_ (~not _:keyword) ...+))
    (pattern (_ . (~not (_ ...)))))

  ;; struct-out exports the constructor this names, so it must be the exported name.
  (struct struct-pattern (exported struct-id result? accessors)
    #:property prop:struct-info
    (lambda (self)
      (match-define (struct-pattern exported struct-id _ _) self)
      (match-define (list* descriptor _ parts) (extract-struct-info (syntax-local-value struct-id)))
      (list* descriptor exported parts))
    #:property prop:struct-field-info
    (lambda (self)
      (match-define (struct-pattern _ struct-id _ _) self)
      (struct-field-info-list (syntax-local-value struct-id)))
    #:property prop:procedure
    (lambda (self stx) (as-struct self stx))
    #:property prop:match-expander
    (lambda (self stx)
      (syntax-parse stx
        [_:by-position (as-struct self stx)]
        [_
         (match-define (struct-pattern _ _ result? accessors) self)
         (by-keyword stx
                     result?
                     accessors
                     "expected patterns by position or by keyword, not both")])))

  (define (as-struct self stx)
    (match-define (struct-pattern _ struct-id _ _) self)
    (syntax-parse stx
      [_:id struct-id]
      [(_ . arguments) (datum->syntax stx (cons struct-id #'arguments) stx stx)]))

  (define-syntax-class (accessed result)
    #:attributes (accessor entry)
    (pattern name:id
      #:with accessor (format-id result "~a-~a" result #'name)
      #:with keyword (key->keyword #'name)
      #:with entry #'(cons 'keyword (quote-syntax accessor))))

  (define (predicate-id result)
    (format-id result "~a?" result))

  ;; The declared name in this module's scope: in the declaring module the name is
  ;; still the struct, and what reports the export says the type's name and place.
  (define (exported-id result)
    (datum->syntax #'here (syntax-e result) result))

  (define-splicing-syntax-class
   (exposed result fields)
   #:attributes (exported value (export 1) (name 1) (name.accessor 1))
   (pattern (~seq #:public ((~var name (accessed result)) ...+))
     #:fail-when (check-duplicate-identifier (attribute name)) "duplicate accessor"
     #:with exported (exported-id result)
     #:with result? (predicate-id result)
     #:with value #'(keyword-pattern (quote-syntax result?) (list name.entry ...))
     #:with (export ...) #'(result? name.accessor ...))
   (pattern (~seq)
     #:with exported (exported-id result)
     #:with result? (predicate-id result)
     #:with ((~var name (accessed result)) ...) fields
     #:with value #`(struct-pattern (quote-syntax exported)
                                    (quote-syntax #,result)
                                    (quote-syntax result?)
                                    (list name.entry ...))
     #:with (export ...) #`((except-out (struct-out #,result) #,result)))))

(define-syntax-parse-rule (define-result result:id
                                         (field:id ...+)
                                         (~optional (~seq #:problem problem:expr))
                                         (~var type (exposed #'result #'(field ...))))
  #:with (value ...) (generate-temporaries #'(field ...))
  (begin
    (struct result (field ...)
      (~? (~@ #:guard (problem-guard (lambda (value ...) (problem value ...)))))
      #:property prop:accessors
      (cons 'result (lambda () (list (cons 'type.name type.name.accessor) ...))))
    (define-syntax type.exported type.value)
    (provide type.export ...
             (rename-out (type.exported result)))))
