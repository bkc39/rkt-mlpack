#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.1")
(define deps '("base"))
(define build-deps
  '("mlpack-lib" "mlpack-extras"
                 ("datasets-core" #:version "0.2")
                 "plot-doc"
                 "plot-gui-lib"
                 "racket-doc"
                 "sandbox-lib"
                 "scribble-lib"))
(define update-implies '("mlpack-lib" "mlpack-extras"))
(define pkg-desc "Documentation for mlpack")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
