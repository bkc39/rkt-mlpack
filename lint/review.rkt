#lang racket/base

(require (only-in review/ext pop-scope push-scope recur track-binding)
         syntax/parse/define
         syntax/parse/pre)

(provide review-syntax
         should-review?)

(define-syntax-parse-rule (with-scope body:expr ...+)
  (dynamic-wind push-scope
                (lambda ()
                  body ...)
                pop-scope))

(define (mark-uses stx)
  (syntax-parse stx
    [x:id (recur #'x)]
    [(a . d)
     (mark-uses #'a)
     (mark-uses #'d)]
    [_ (void)]))

(define-splicing-syntax-class formal
                              #:attributes ([kept 1] table)
                              (pattern (~seq #:hyperparameters table:id)
                                #:with (kept ...) #'())
                              (pattern one
                                #:with (kept ...) #'(one)
                                #:attr table #f))

(define forest-suffixes
  (list "-fit"
        "-params"
        "-predict"
        "-result?"
        "-result-feature-importances"
        "-result-n-features-in"
        "-result-tree"))

(define-splicing-syntax-class forest-option
                              #:attributes (value suffixes)
                              (pattern (~seq #:criterion value)
                                #:attr suffixes '("-predict-proba" "-result-classes"))
                              (pattern (~seq _:keyword value)
                                #:attr suffixes '()))

(define-syntax-class reviewed-form
  #:datum-literals (define-cstruct define-forest
                     define-hyperparameters
                     define-splicing-syntax-class
                     define-syntax-class
                     define-syntax-parse-rule
                     define-tree-accessors
                     define/who
                     test-case
                     test-twin)
  (pattern (define-syntax-parse-rule (name:id . _)
             body ...)
    #:attr review (lambda ()
                    (track-binding #'name)
                    (mark-uses #'(body ...))))
  (pattern ((~or* define-splicing-syntax-class define-syntax-class) (~or* name:id (name:id . _))
                                                                    . body)
    #:attr review (lambda ()
                    (track-binding #'name #:check-usages? #f)
                    (mark-uses #'body)))
  (pattern (define-cstruct name:id
             ([field:id type] ...)
             _ ...)
    #:do [(define prefix (substring (symbol->string (syntax-e #'name)) 1))]
    #:attr review (lambda ()
                    (for-each recur (attribute type))
                    (track-binding #'name #:check-usages? #f)
                    (track-binding #'name "~a-pointer" #:check-usages? #f)
                    (for ([field (in-list (attribute field))])
                      (track-binding field (string-append prefix "-~a") #:check-usages? #f))))
  (pattern (define-hyperparameters name:id
             [_:id default:expr] ...)
    #:attr review (lambda ()
                    (track-binding #'name)
                    (for-each recur (attribute default))))
  (pattern ((~and head define/who) (name:id f:formal ...) body ...+)
    #:attr review (lambda ()
                    (recur #'head)
                    (for-each recur (filter values (attribute f.table)))
                    (track-binding #'name)
                    (recur #'(lambda (f.kept ... ...)
                               body ...))))
  (pattern ((~and head define-tree-accessors) result:id (~seq _:keyword accessor:id) ...)
    #:attr review (lambda ()
                    (recur #'head)
                    (recur #'result)
                    (for-each track-binding (attribute accessor))))
  (pattern ((~and head define-forest) model:id option:forest-option ...)
    #:attr review (lambda ()
                    (recur #'head)
                    (for-each recur (attribute option.value))
                    (for ([suffix (in-list
                                   (apply append forest-suffixes (attribute option.suffixes)))])
                      (track-binding #'model (string-append "~a" suffix)))))
  (pattern ((~and head (~or* test-case test-twin)) name body ...)
    #:attr review (lambda ()
                    (recur #'head)
                    (recur #'name)
                    (with-scope (for-each recur (attribute body))))))

(define (should-review? stx)
  (syntax-parse stx
    [_:reviewed-form #t]
    [_ #f]))

(define (review-syntax stx)
  (syntax-parse stx
    [form:reviewed-form ((attribute form.review))]))
