#lang racket/base

;; Writes the committed model files that are absent. A file once committed is never
;; rewritten: a change of format adds a directory.

(require (for-syntax racket/base)
         mlpack
         (only-in racket/file make-directory*)
         (only-in racket/runtime-path define-runtime-path)
         (only-in "../private/model-probes.rkt" probe-fit probe-name probe-observe probes))

(define-runtime-path v1 "v1")

(module+ test
  )

(make-directory* v1)
(for ([p (in-list probes)])
  (define model-path (build-path v1 (string-append (probe-name p) ".model")))
  (define probe-path (build-path v1 (string-append (probe-name p) ".rktd")))
  (unless (or (file-exists? model-path) (file-exists? probe-path))
    (define m ((probe-fit p)))
    (save-model m model-path)
    (call-with-output-file probe-path
                           (lambda (out)
                             (write (hasheq 'probe ((probe-observe p) m) 'mlpack mlpack-version) out)
                             (newline out)))))
