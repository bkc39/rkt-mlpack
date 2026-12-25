#lang racket/base

(require (only-in racket/sandbox sandbox-eval-limits sandbox-memory-limit sandbox-path-permissions)
         (only-in scribble/example make-base-eval))

(provide make-mlpack-eval)

(define (make-mlpack-eval #:writable [writable '()] . setup)
  (parameterize ([sandbox-memory-limit #f]
                 [sandbox-eval-limits #f]
                 [sandbox-path-permissions
                  (append
                   (for/list ([dir (in-list writable)])
                     (list 'write
                           (byte-regexp (bytes-append #"^"
                                                      (regexp-quote (path->bytes (path->directory-path
                                                                                  dir)))))))
                   (sandbox-path-permissions))])
    (apply make-base-eval
           #:lang 'racket/base
           '(require mlpack
                     racket/match)
           setup)))
