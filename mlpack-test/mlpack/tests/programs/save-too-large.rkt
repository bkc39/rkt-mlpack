#lang racket/base

(require mlpack)

(module+ main
  (define path (vector-ref (current-command-line-arguments) 0))
  (define scale (list->host-vector (build-list 100000 exact->inexact)))
  (with-handlers ([exn:fail:mlpack? (lambda (e) (display (exn-message e)))])
    (save-model (max-abs-scaler-result scale) path)))
