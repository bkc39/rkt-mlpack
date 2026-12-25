#lang racket/base

(require (only-in syntax/parse/define define-syntax-parse-rule))

(provide let-result)

(define-syntax-parse-rule (let-result _ _ ...)
  (error 'let-result "not implemented"))
