#lang info

#|review: ignore|#

(define collection "mlpack-lint")
(define deps '("base" "review"))
(define compile-omit-paths '("tests"))
(define review-exts '((mlpack-lint/review should-review? review-syntax)))
(define pkg-desc "raco review rules for the mlpack packages' macros")
(define license 'Apache-2.0)
