#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.1")
(define deps
  '(("mlpack-lib" #:version "0.1") ("mlpack-extras" #:version "0.1") ("mlpack-doc" #:version "0.1")))
(define implies '("mlpack-lib" "mlpack-extras" "mlpack-doc"))
(define pkg-desc "Racket bindings to mlpack's classical machine learning algorithms")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
