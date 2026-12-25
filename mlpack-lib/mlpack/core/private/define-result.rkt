#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in racket/match define-match-expander)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide define-result)

(begin-for-syntax
  (define-splicing-syntax-class
   argument
   #:attributes (pattern)
   (pattern (~seq key:keyword (~optional given))
     #:with own-name (format-id #'key "~a" (keyword->string (syntax-e #'key)))
     #:with pattern #'(~? given own-name))))

;; A stand-in whose patterns match the whole value, so that the laws load and fail.
(define-syntax-parse-rule (define-result result:id
                                         (field:id ...+)
                                         (~optional (~seq #:public (public:id ...+))
                                                    #:defaults ([(public 1) (list)])))
  #:with result? (format-id #'result "~a?" #'result)
  #:with (accessor ...) (for/list ([name (in-list (attribute public))])
                          (format-id #'result "~a-~a" #'result name))
  (begin
    (struct result (field ...))
    (define-match-expander pattern
      (syntax-parser
        [(_ a:argument (... ...)) #'(and a.pattern (... ...))]))
    (provide result?
             accessor ...
             (rename-out (pattern result)))))
