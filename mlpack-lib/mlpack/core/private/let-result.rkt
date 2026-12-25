#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/list append*)
                     syntax/parse/pre)
         (only-in racket/match match match-define)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "exn.rkt" raise-mlpack))

(provide let-result
         prop:accessors)

;; a thunk: derived accessors are defined after the type
(define-values (prop:accessors _has-accessors? accessors-of) (make-struct-type-property 'accessors))

(define (result-values keys v)
  (match-define (cons type get-accessors)
    (accessors-of v (lambda () (raise-mlpack 'let-result "~s: expected a result, got ~e" keys v))))
  (define accessors (get-accessors))
  (define (key->accessor key)
    (match (assq key accessors)
      [(cons _ accessor) accessor]
      [#f (raise-mlpack 'let-result "~a has no accessor ~a, only ~s" type key (map car accessors))]))
  (define chosen (map key->accessor keys))
  (apply values (map (lambda (accessor) (accessor v)) chosen)))

(begin-for-syntax
  (define-syntax-class binding
    #:description "a name or [name accessor]"
    #:opaque
    #:attributes (name accessor)
    (pattern name:id
      #:with accessor #'name)
    (pattern [name:id accessor:id]))

  (define-syntax-class clause
    #:description #f
    #:attributes ([name 1] [accessor 1] result)
    (pattern (~and (~describe #:opaque "a clause [(name ...) result]" [(_ ...) _:expr])
                   [(:binding ...) result])))

  (define-syntax-class clauses
    #:description #f
    #:attributes ([name 2] [accessor 2] [result 1])
    (pattern (~and (~describe "clauses ([(name ...) result] ...)" (_ ...)) (:clause ...))
      #:fail-when (check-duplicate-identifier (append* (attribute name))) "duplicate name"))

  (define-syntax-class body
    #:opaque
    #:description "a body"
    (pattern (_:expr ...+))))

(define-syntax-parse-rule (let-result c:clauses
                            . b:body)
  (let-values ([(c.name ...) (result-values '(c.accessor ...) c.result)] ...)
    . b))
