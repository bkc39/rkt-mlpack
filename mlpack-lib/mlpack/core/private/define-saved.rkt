#lang racket/base

(require (for-syntax racket/base
                     syntax/parse/pre)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "saved.rkt" codec))

(provide define-model-kind
         define-model-record
         (struct-out model-kind))

(struct model-kind (name predicate codec))

(define (unimplemented . _)
  (error 'define-saved "unimplemented"))

(define-syntax-parse-rule (define-model-record id:id _struct-id:id . _)
  (define id (codec "" 0 unimplemented unimplemented unimplemented)))

(define-syntax-parse-rule (define-model-kind id:id struct-id:id . _)
  (define id (model-kind (symbol->string 'struct-id) unimplemented #f)))
