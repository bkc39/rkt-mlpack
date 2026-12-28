#lang racket/base

(require (only-in racket/match match)
         (only-in racket/string string-replace)
         (only-in racket/struct struct->list)
         (only-in racket/syntax format-id)
         (only-in review/ext pop-scope push-scope recur track-binding track-warning)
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

(define (parts stx)
  (match (syntax-e stx)
    [(? vector? v) (vector->list v)]
    [(box part) (list part)]
    [(? hash? h) (hash-values h)]
    [(? prefab-struct-key record) (struct->list record)]
    [_ '()]))

;; Data is no call, but a name in it can be one that a test evaluates.
(define (mark-data stx depth)
  (define (mark part)
    (mark-data part depth))
  (syntax-parse stx
    #:datum-literals (quasiquote unquote unquote-splicing)
    [((~or* unquote unquote-splicing) e)
     #:when (= depth 1)
     (recur #'e)]
    [((~or* unquote unquote-splicing) e) (mark-data #'e (sub1 depth))]
    [(quasiquote e) (mark-data #'e (add1 depth))]
    [(a . d)
     (mark #'a)
     (mark #'d)]
    [_:id (mark-uses stx)]
    [_ (for-each mark (parts stx))]))

(define-splicing-syntax-class formal
                              #:attributes ([kept 1] table)
                              (pattern (~seq #:hyperparameters table:id)
                                #:with (kept ...) #'())
                              (pattern one
                                #:with (kept ...) #'(one)
                                #:attr table #f))

(define forest-suffixes (list "-fit" "-params" "-predict" "-result-tree"))

(define (type-expressions stx)
  (syntax-parse stx
    #:datum-literals (codec)
    [(codec e) (list #'e)]
    [(_ part ...) (apply append (map type-expressions (attribute part)))]
    [_ '()]))

(define-splicing-syntax-class forest-option
                              #:attributes (value suffixes)
                              (pattern (~seq #:criterion value)
                                #:attr suffixes '("-predict-proba"))
                              (pattern (~seq _:keyword value)
                                #:attr suffixes '()))

(define-syntax-class bound-name
  (pattern (~or* name:id [name:id _])))

(define-syntax-class unbounded-message
  #:description #f
  (pattern message:str
    #:when (regexp-match? #rx"~[.]?[evEV]|~[.][asAS]" (string-replace (syntax-e #'message) "~~" ""))))

(define-splicing-syntax-class
 unbounded-call
 #:description #f
 #:datum-literals (apply eprintf error format fprintf log-error printf raise-user-error)
 (pattern (~seq (~optional apply) (~or* eprintf format log-error printf) :unbounded-message _ ...))
 (pattern (~seq (~optional apply) (~or* error fprintf raise-user-error) _ :unbounded-message _ ...)))

(define (test-source? stx)
  (define source (syntax-source stx))
  (and (path? source) (regexp-match? #rx"mlpack-test/" source)))

(define-syntax-class reviewed-form
  #:datum-literals (define-cstruct define-forest
                     define-model-kind
                     define-model-record
                     define-hyperparameters
                     define-splicing-syntax-class
                     define-syntax-class
                     define-syntax-parse-rule
                     define-result
                     define-tree-accessors
                     define/who
                     let-result
                     quasiquote
                     quote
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
  (pattern (quote datum)
    #:attr review (lambda () (mark-uses #'datum)))
  (pattern (quasiquote datum)
    #:attr review (lambda () (mark-data #'datum 1)))
  (pattern (:unbounded-call)
    #:when (not (test-source? this-syntax))
    #:attr review (lambda ()
                    (track-warning this-syntax
                                   "this can print the whole of a large value: use bounded-format")
                    (for-each recur (syntax->list this-syntax))))
  (pattern ((~and head define/who) (name:id f:formal ...) body ...+)
    #:attr review (lambda ()
                    (recur #'head)
                    (for-each recur (filter values (attribute f.table)))
                    (track-binding #'name)
                    (recur #'(lambda (f.kept ... ...)
                               body ...))))
  (pattern ((~and head define-result) name:id
                                      (field:id ...)
                                      (~optional (~seq #:problem problem))
                                      (~optional (~seq #:public (public:id ...))
                                                 #:defaults ([(public 1) '()])))
    #:do [(define prefix (symbol->string (syntax-e #'name)))
          (define opaque? (pair? (attribute public)))
          (define (accessor id)
            (format-id id "~a-~a" prefix id))]
    #:attr
    review
    (lambda ()
      (recur #'head)
      (when (attribute problem)
        (recur #'(lambda () problem)))
      (track-binding #'name #:check-usages? #f)
      (track-binding #'name "~a?" #:check-usages? #f)
      (for ([id (in-list (attribute field))])
        (track-binding id (string-append prefix "-~a") #:check-usages? opaque? #:related-to #'name))
      (with-scope (for ([id (in-list (attribute public))])
                    (recur (accessor id))))))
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
                      (track-binding #'model (string-append "~a" suffix)))
                    (track-binding #'model "~a-kind" #:check-usages? #f)))
  (pattern ((~and head (~or* (~and kind define-model-kind) define-model-record))
            name:id
            struct:id
            (~optional (~seq #:problem problem))
            [_:id type] ...)
    #:attr review (lambda ()
                    (recur #'head)
                    (recur #'struct)
                    (track-binding #'name #:check-usages? (not (attribute kind)))
                    (when (attribute problem)
                      (recur #'problem))
                    (for-each recur (apply append (map type-expressions (attribute type))))))
  (pattern ((~and head let-result) ([(bound:bound-name ...) result] ...) body ...+)
    #:attr review (lambda ()
                    (recur #'head)
                    (for-each recur (attribute result))
                    (with-scope (for ([name (in-list (apply append (attribute bound.name)))])
                                  (track-binding name))
                                (with-scope (for-each recur (attribute body))))))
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
