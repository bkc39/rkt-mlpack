#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.2")
(define deps '("base" ("mlpack-lib" #:version "0.2")))
(define update-implies '("mlpack-lib"))
(define pkg-desc "What the mlpack packages add to mlpack in Racket alone (no documentation)")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
