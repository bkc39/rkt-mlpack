#lang racket/base

(provide expansion-message)

(define-namespace-anchor here)

(define (expansion-message form)
  (parameterize ([current-namespace (namespace-anchor->empty-namespace here)]
                 [error-print-source-location #f])
    (with-handlers ([exn:fail:syntax? exn-message])
      (namespace-require 'racket/base)
      (expand form)
      'expanded)))
