#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-matrix check-result choice-code)
         (only-in racket/match match-define)
         (only-in "kernels.rkt" _kernel-pointer arguments->kernel kernel-gamma))

(provide nystroem-fit
         nystroem-fit-transform
         nystroem-params
         nystroem-transform)

(define-result nystroem-result (components kernel gamma degree coef0))

(define-hyperparameters nystroem-params
  [n-components 100]
  [kernel 'rbf]
  [gamma #f]
  [degree 3]
  [coef0 1]
  [selection 'random]
  [random-state 0])

(define-native mlpackrkt-nystroem-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _int64 _int64 _int64 _pointer
                     -> _int))

(define-native
 mlpackrkt-nystroem-transform
 (_fun #:blocking? #t _pointer _kernel-pointer _pointer _int64 _int64 _pointer _int64 _pointer
       -> _int))

(define selection-codes (hasheq 'random 0 'k-means 1))

(define (fit who X n-components kernel gamma degree coef0 selection random-state)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (check-count who 'n-components n-components)
  (define options (arguments->kernel who kernel gamma degree coef0 cols))
  (define selection-code (choice-code who 'selection selection-codes selection))
  (check-count who 'random-state random-state #:least 0)
  (define kept (min n-components rows))
  (define components (blank-matrix kept cols))
  (call-native who
               (lambda (call)
                 (mlpackrkt-nystroem-fit call
                                         (host-matrix-memory X)
                                         rows
                                         cols
                                         kept
                                         selection-code
                                         random-state
                                         (host-matrix-memory components))))
  (nystroem-result components kernel (kernel-gamma options) degree coef0))

(define (transform who result X)
  (check-result who 'nystroem-result nystroem-result? result)
  (match-define (nystroem-result components kernel gamma degree coef0) result)
  (check-matrix who "result: components" components)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (unless (= cols (host-matrix-cols components))
    (raise-mlpack who "X: expected ~a columns, got ~a" (host-matrix-cols components) cols))
  (define n-components (host-matrix-rows components))
  (define options (arguments->kernel who kernel gamma degree coef0 cols))
  (define out (blank-matrix rows n-components))
  (call-native who
               (lambda (call)
                 (mlpackrkt-nystroem-transform call
                                               options
                                               (host-matrix-memory X)
                                               rows
                                               cols
                                               (host-matrix-memory components)
                                               n-components
                                               (host-matrix-memory out))))
  out)

(define/who (nystroem-fit who X #:hyperparameters nystroem-params)
  (fit who X n-components kernel gamma degree coef0 selection random-state))

(define/who (nystroem-transform who result X) (transform who result X))

(define/who (nystroem-fit-transform who X #:hyperparameters nystroem-params)
  (define result (fit who X n-components kernel gamma degree coef0 selection random-state))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind nystroem-kind
                     nystroem-result
                     [components float64-matrix]
                     [kernel symbol]
                     [gamma flonum]
                     [degree count]
                     [coef0 real]))
