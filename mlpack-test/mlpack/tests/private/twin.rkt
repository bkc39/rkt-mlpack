#lang racket/base

(require (only-in json read-json write-json)
         (only-in racket/port with-input-from-string with-output-to-string)
         (only-in racket/system system*)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define)

(provide ask-twin
         test-twin)

;; The Nix check and shell set this to a Python with scikit-learn.
(define python (getenv "MLPACK_TWIN_PYTHON"))

;; Its OpenMP loops are far slower on a busy machine than on one thread.
(define twin-environment
  (let ([environment (environment-variables-copy (current-environment-variables))])
    (environment-variables-set! environment #"OMP_NUM_THREADS" #"1")
    environment))

(define (ask-twin script requests)
  (define answered? #f)
  (define answers
    (with-output-to-string (lambda ()
                             (with-input-from-string
                              (with-output-to-string (lambda () (write-json requests)))
                              (lambda ()
                                (parameterize ([current-environment-variables twin-environment])
                                  (set! answered? (system* python (path->string script)))))))))
  (unless answered?
    (error 'ask-twin "~a failed" script))
  (with-input-from-string answers read-json))

(define-syntax-parse-rule (test-twin name:expr body:expr ...+)
  (if python
      (test-case name
        body ...)
      (eprintf "skipped without MLPACK_TWIN_PYTHON: ~a\n" name)))
