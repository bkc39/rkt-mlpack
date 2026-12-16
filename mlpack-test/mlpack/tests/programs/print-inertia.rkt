#lang racket/base

(require mlpack)

(module+ main
  (define X (list*->host-matrix '((0 0) (0 2) (10 10) (10 12))))
  (display (kmeans-result-inertia (kmeans-fit X #:n-clusters 2))))
