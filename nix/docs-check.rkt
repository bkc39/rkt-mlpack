#lang racket/base

;; Fails unless the installed manual documents every export of `mlpack` and
;; `mlpack/extras`, and the Racket examples of the file given run.

(require (only-in racket/file file->string)
         (only-in rackunit/docs-complete check-docs))

(define (undocumented module-path)
  (define complaint (open-output-string))
  (parameterize ([current-error-port complaint])
    (check-docs module-path))
  (get-output-string complaint))

(define (racket-blocks markdown)
  (regexp-match* #px"(?m:^```racket\n)(.*?)(?m:^```)" markdown #:match-select cadr))

(define (run-block block)
  (parameterize ([current-namespace (make-base-namespace)])
    (for ([form (in-port read (open-input-string block))])
      (eval form))))

(module+ main
  (for ([module-path (in-list '(mlpack mlpack/extras))])
    (define missing (undocumented module-path))
    (unless (equal? missing "")
      (raise-user-error 'docs-check "~a" missing)))
  (define blocks (racket-blocks (file->string (vector-ref (current-command-line-arguments) 0))))
  (when (null? blocks)
    (raise-user-error 'docs-check "no Racket example to run"))
  (for-each run-block blocks))
