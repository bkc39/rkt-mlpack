#lang racket/base

(require (for-label racket/base))
(require (for-syntax racket/base
                     syntax/parse/pre)
         (only-in scribble/manual defform)
         (only-in syntax/parse/define define-syntax-parse-rule))

(provide defpattern)

(begin-for-syntax
  ;; Scribble spaces a form by its parts' columns, which here come from two files.
  (define (in-a-row . parts)
    (define (located part datum column width)
      (datum->syntax part datum (list 'defpattern 1 column (add1 column) width)))
    (define-values (end row)
      (for/fold ([column 1]
                 [row '()])
                ([part (in-list parts)])
        (define width (string-length (symbol->string (syntax-e part))))
        (values (+ column width 1) (cons (located part (syntax-e part) column width) row))))
    (located #f (reverse row) 0 end)))

(define-syntax-parse-rule (defpattern result:id key:keyword ...+)
  #:with form (in-a-row #'result #'argument #'(... ...))
  (defform #:kind "match pattern"
           form
           #:grammar ([argument (code:line keyword pat) keyword] [keyword key ...])))
