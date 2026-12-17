#lang racket/base

(require (only-in ffi/unsafe _double _int64 define-cstruct)
         (only-in mlpack/core/private/scalars check-count check-finite check-positive choice-code))

(provide _kernel
         _kernel-pointer
         arguments->kernel
         kernel-gamma)

(define-cstruct _kernel
  ([kind _int64]
   [gamma _double]
   [degree _double]
   [coef0 _double])
  #:malloc-mode 'atomic-interior)

(define kernel-codes (hasheq 'linear 0 'poly 1 'rbf 2 'sigmoid 3 'cosine 4))

(define (arguments->kernel who kernel gamma degree coef0 cols)
  (define kind (choice-code who 'kernel kernel-codes kernel))
  (when gamma
    (check-positive who 'gamma gamma))
  (check-count who 'degree degree)
  (check-finite who 'coef0 coef0)
  (make-kernel kind
               (real->double-flonum (or gamma (/ cols)))
               (real->double-flonum degree)
               (real->double-flonum coef0)))
