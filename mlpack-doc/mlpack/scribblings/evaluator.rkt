#lang racket/base

(require (only-in racket/sandbox sandbox-eval-limits sandbox-memory-limit)
         (only-in scribble/example make-base-eval))

(provide make-mlpack-eval)

(define (make-mlpack-eval . setup)
  (parameterize ([sandbox-memory-limit #f]
                 [sandbox-eval-limits #f])
    (apply make-base-eval #:lang 'racket/base '(require mlpack) setup)))
