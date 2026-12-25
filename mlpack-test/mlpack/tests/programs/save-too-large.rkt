#lang racket/base

(require mlpack
         (only-in racket/cmdline command-line))

(define descriptors "/proc/self/fd")

;; Empty where the system does not list a process's descriptors in /proc.
(define (deleted-files-held)
  (for*/list ([descriptor (if (directory-exists? descriptors)
                              (directory-list descriptors #:build? #t)
                              '())]
              [file (in-value (path->string (resolve-path descriptor)))]
              #:when (regexp-match? #rx" [(]deleted[)]$" file))
    file))

(module+ main
  (command-line #:args (path size)
                (define scale (list->host-vector (build-list (string->number size) exact->inexact)))
                (with-handlers ([exn:fail:mlpack? (lambda (e) (displayln (exn-message e)))])
                  (save-model (max-abs-scaler-result scale) path))
                (printf "deleted files held: ~s\n" (deleted-files-held))))
