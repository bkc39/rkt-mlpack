#lang racket/base

(require (only-in json json-null)
         mlpack/core
         mlpack/density
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path kernel-density.py "python/kernel_density.py")

;; Far from larger data scikit-learn's bounds lose the density: near the digits
;; the logarithm of one was -31086 instead of -24478.
(define names '("iris" "wine" "moons"))

;; No distance in the data is a bandwidth.
(test-twin "densities are scikit-learn's, near the data and far from it"
  (define matrices
    (for/hash ([data (in-list names)])
      (values data (list*->host-matrix (rows-of kernel-density.py data)))))
  (check-twin
   kernel-density.py
   (for*/list ([data (in-list names)]
               [kernel (in-list '("gaussian" "tophat" "epanechnikov" "exponential" "linear"))]
               [bandwidth (in-list '(0.317 20.31 "scott" "silverman"))])
     (hasheq 'ask "score" 'data data 'kernel kernel 'bandwidth bandwidth))
   (lambda (request theirs)
     (match-define (hash* ['data data] ['kernel kernel] ['bandwidth given]) request)
     (match-define (hash* ['queries queries] ['densities densities] ['bandwidth bandwidth]) theirs)
     (define fitted
       (kernel-density-fit (hash-ref matrices data)
                           #:kernel (string->symbol kernel)
                           #:bandwidth (if (string? given)
                                           (string->symbol given)
                                           given)))
     (check-close (list (kernel-density-result-bandwidth fitted)) (list bandwidth) 1e-14)
     (check-close (host-vector->list (kernel-density-score-samples fitted
                                                                   (list*->host-matrix queries)))
                  (for/list ([density (in-list densities)])
                    (if (eq? density (json-null)) -inf.0 density))
                  1e-9))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults kernel-density.py (kernel-density-params)))
