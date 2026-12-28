#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.2")
(define deps
  '(("mlpack-lib" #:version "0.2") ("mlpack-extras" #:version "0.2") ("mlpack-doc" #:version "0.2")))
(define implies '("mlpack-lib" "mlpack-extras" "mlpack-doc"))
(define pkg-desc "Racket bindings to mlpack's classical machine learning algorithms")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
