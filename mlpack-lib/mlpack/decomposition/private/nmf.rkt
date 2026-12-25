#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  copy-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-matrix?
                  host-vector-memory
                  host-vector-ref)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-matrix
                  check-nonnegative
                  check-result
                  choice-code)
         (only-in racket/match match)
         (only-in "projection.rkt" reconstruct))

(provide nmf-fit
         nmf-fit-transform
         nmf-inverse-transform
         nmf-params)

(define-result nmf-result (components reconstruction-err n-iter))

(define-hyperparameters nmf-params
  [n-components #f]
  [init 'random]
  [solver 'mu]
  [beta-loss 'frobenius]
  [tol 1e-4]
  [max-iter 200]
  [random-state 0])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-components _int64]
   [init _int64]
   [update _int64]
   [max-iter _int64]
   [random-state _int64]
   [tol _double])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-nmf-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define random-code 0)

(define given-code 1)

(define multiplicative-codes (hasheq 'frobenius 0 'kullback-leibler 1))

(define als-code 2)

(define (update-code who solver beta-loss)
  (define loss-code (choice-code who 'beta-loss multiplicative-codes beta-loss))
  (case solver
    [(mu) loss-code]
    [(als)
     (unless (eq? beta-loss 'frobenius)
       (raise-mlpack who "beta-loss: the solver als has only frobenius, got ~a" beta-loss))
     als-code]
    [else (raise-mlpack who "solver: expected one of als, mu, got ~e" solver)]))

(define (check-shape who key m rows cols)
  (check-matrix who key m)
  (unless (and (= (host-matrix-rows m) rows) (= (host-matrix-cols m) cols))
    (raise-mlpack who
                  "~a: expected ~a×~a, got ~a×~a"
                  key
                  rows
                  cols
                  (host-matrix-rows m)
                  (host-matrix-cols m))))

(define (starting-matrices who init n-components rows cols)
  (match init
    ['random
     (define kept (or n-components cols))
     (check-count who 'n-components kept #:most (max rows cols))
     (values (blank-matrix rows kept) (blank-matrix kept cols) random-code)]
    [(list (? host-matrix? scores) (? host-matrix? components))
     (define kept (or n-components (host-matrix-rows components)))
     (check-count who 'n-components kept #:most (max rows cols))
     (check-shape who "init: scores" scores rows kept)
     (check-shape who "init: components" components kept cols)
     (values (copy-matrix scores) (copy-matrix components) given-code)]
    [_ (raise-mlpack who "init: expected random, or a list of scores and components, got ~e" init)]))

(define (fit who X n-components init solver beta-loss tol max-iter random-state)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define-values (scores components init-code) (starting-matrices who init n-components rows cols))
  (define update (update-code who solver beta-loss))
  (check-nonnegative who 'tol tol)
  (check-count who 'max-iter max-iter #:least 0)
  (check-count who 'random-state random-state #:least 0)
  (define options
    (make-options rows
                  cols
                  (host-matrix-rows components)
                  init-code
                  update
                  max-iter
                  random-state
                  (real->double-flonum tol)))
  (define n-iter (blank-vector 1 'int64))
  (define reconstruction-err (blank-vector 1 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-nmf-fit call
                                    options
                                    (host-matrix-memory X)
                                    (host-matrix-memory components)
                                    (host-matrix-memory scores)
                                    (host-vector-memory n-iter)
                                    (host-vector-memory reconstruction-err))))
  (values (nmf-result components (host-vector-ref reconstruction-err 0) (host-vector-ref n-iter 0))
          scores))

(define/who (nmf-fit who X #:hyperparameters nmf-params)
  (define-values (result _) (fit who X n-components init solver beta-loss tol max-iter random-state))
  result)

(define/who (nmf-fit-transform who X #:hyperparameters nmf-params)
  (fit who X n-components init solver beta-loss tol max-iter random-state))

(define/who (nmf-inverse-transform who result X)
  (check-result who 'nmf-result nmf-result? result)
  (reconstruct who X (nmf-result-components result)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind nmf-kind
                     nmf-result
                     [components float64-matrix]
                     [reconstruction-err flonum]
                     [n-iter count]))
