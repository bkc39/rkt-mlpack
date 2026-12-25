#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-matrix check-result)
         (only-in "projection.rkt" project reconstruct))

(provide tsvd-fit
         tsvd-fit-transform
         tsvd-inverse-transform
         tsvd-params
         tsvd-transform)

(define-result tsvd-result (components explained-variance explained-variance-ratio singular-values))

(define-hyperparameters tsvd-params
  [n-components 2]
  [n-iter 5]
  [n-oversamples 10]
  [random-state 0])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-components _int64]
   [n-oversamples _int64]
   [n-iter _int64]
   [random-state _int64])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-tsvd-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define (fit who X n-components n-iter n-oversamples random-state)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (check-count who 'n-components n-components #:most (min rows cols))
  (check-count who 'n-iter n-iter #:least 0)
  (check-count who 'n-oversamples n-oversamples #:least 0)
  (check-count who 'random-state random-state #:least 0)
  (define options (make-options rows cols n-components n-oversamples n-iter random-state))
  (define components (blank-matrix n-components cols))
  (define singular-values (blank-vector n-components 'float64))
  (define explained-variance (blank-vector n-components 'float64))
  (define explained-variance-ratio (blank-vector n-components 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-tsvd-fit call
                                     options
                                     (host-matrix-memory X)
                                     (host-matrix-memory components)
                                     (host-vector-memory singular-values)
                                     (host-vector-memory explained-variance)
                                     (host-vector-memory explained-variance-ratio))))
  (tsvd-result components explained-variance explained-variance-ratio singular-values))

(define (transform who result X)
  (check-result who 'tsvd-result tsvd-result? result)
  (project who X (tsvd-result-components result)))

(define/who (tsvd-fit who X #:hyperparameters tsvd-params)
  (fit who X n-components n-iter n-oversamples random-state))

(define/who (tsvd-transform who result X) (transform who result X))

(define/who (tsvd-inverse-transform who result X)
  (check-result who 'tsvd-result tsvd-result? result)
  (reconstruct who X (tsvd-result-components result)))

(define/who (tsvd-fit-transform who X #:hyperparameters tsvd-params)
  (define result (fit who X n-components n-iter n-oversamples random-state))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind tsvd-kind
                     tsvd-result
                     [components float64-matrix]
                     [explained-variance float64-vector]
                     [explained-variance-ratio float64-vector]
                     [singular-values float64-vector]))
