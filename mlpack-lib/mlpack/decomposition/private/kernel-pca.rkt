#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->list
                  host-vector-memory
                  matrix-left-columns
                  vector-prefix)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-matrix)
         (only-in racket/list count)
         (only-in "kernels.rkt" _kernel arguments->kernel))

(provide kernel-pca-fit
         kernel-pca-fit-transform
         kernel-pca-params
         (struct-out kernel-pca-result))

(struct kernel-pca-result (eigenvalues eigenvectors))

(define-hyperparameters kernel-pca-params
  [n-components #f]
  [kernel 'linear]
  [gamma #f]
  [degree 3]
  [coef0 1])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-components _int64]
   [kernel _kernel])
  #:malloc-mode 'atomic-interior)

(define-native mlpackrkt-kernel-pca-fit
               (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer
                     -> _int))

(define (fit who X n-components kernel gamma degree coef0)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define wanted (or n-components rows))
  (check-count who 'n-components wanted #:most rows)
  (define options
    (make-options rows cols wanted (arguments->kernel who kernel gamma degree coef0 cols)))
  (define eigenvalues (blank-vector wanted 'float64))
  (define eigenvectors (blank-matrix rows wanted))
  (define scores (blank-matrix rows wanted))
  (call-native who
               (lambda (call)
                 (mlpackrkt-kernel-pca-fit call
                                           options
                                           (host-matrix-memory X)
                                           (host-vector-memory eigenvalues)
                                           (host-matrix-memory eigenvectors)
                                           (host-matrix-memory scores))))
  (define kept (or n-components (count positive? (host-vector->list eigenvalues))))
  (if (= kept wanted)
      (values (kernel-pca-result eigenvalues eigenvectors) scores)
      (values (kernel-pca-result (vector-prefix eigenvalues kept)
                                 (matrix-left-columns eigenvectors kept))
              (matrix-left-columns scores kept))))

(define/who (kernel-pca-fit who X #:hyperparameters kernel-pca-params)
  (define-values (result _) (fit who X n-components kernel gamma degree coef0))
  result)

(define/who (kernel-pca-fit-transform who X #:hyperparameters kernel-pca-params)
  (fit who X n-components kernel gamma degree coef0))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide kernel-pca-kind) ;; noqa
  (define-model-kind kernel-pca-kind
                     kernel-pca-result
                     [eigenvalues float64-vector]
                     [eigenvectors float64-matrix]))
