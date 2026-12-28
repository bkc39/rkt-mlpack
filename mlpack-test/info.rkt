#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.2")
(define deps '("base"))
(define build-deps
  '("compiler-lib" ("datasets-core" #:version "0.4") "mlpack-extras" "mlpack-lib" "rackunit-lib"))
(define pkg-desc "Tests for mlpack")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
