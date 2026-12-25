#lang info

#|review: ignore|#

(define collection 'multi)
(define version "0.1")
(define native-version "0.1")
(define deps
  `(("base" #:version "9.3")
    ("datasets-core" #:version "0.1")
    ("mlpack-x86_64-linux" #:platform "x86_64-linux" #:version ,native-version)
    ("mlpack-x86_64-linux" #:platform "x86_64-linux-natipkg" #:version ,native-version)
    ("mlpack-aarch64-linux" #:platform "aarch64-linux" #:version ,native-version)
    ("mlpack-aarch64-linux" #:platform "aarch64-linux-natipkg" #:version ,native-version)
    ("mlpack-aarch64-macosx" #:platform "aarch64-macosx" #:version ,native-version)
    ("mlpack-aarch64-macosx" #:platform "aarch64-darwin" #:version ,native-version)))
(define pkg-desc
  "Racket bindings to mlpack's classical machine learning algorithms (no documentation)")
(define pkg-authors '(bkc))
(define license 'Apache-2.0)
