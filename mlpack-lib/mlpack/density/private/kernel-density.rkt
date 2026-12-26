#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer _void)
         (only-in mlpack/core/private/array
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->list
                  host-vector-memory)
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model native-model-pointer)
         (only-in mlpack/core/private/rows-tree
                  fit-rows-tree
                  rows-tree-codec
                  rows-tree-model
                  tree-shape-problem)
         (only-in mlpack/core/private/scalars
                  check-fraction
                  check-matrix
                  check-result
                  check-width
                  choice-code
                  choice-problem
                  flonum-problem)
         (only-in racket/match match match-define)
         (only-in "volumes.rkt" log-kernel-integral))

(provide kernel-density-fit
         kernel-density-params
         kernel-density-score
         kernel-density-score-samples)

(define-result kernel-density-result
               (tree n-samples-fit n-features-in bandwidth kernel rtol)
               #:problem kernel-density-problem
               #:public (n-samples-fit n-features-in bandwidth))

(define (kernel-density-problem tree n-samples-fit n-features-in bandwidth kernel rtol)
  (cond
    [(tree-shape-problem tree n-samples-fit n-features-in)]
    [(flonum-problem 'bandwidth bandwidth)]
    [(not (< 0.0 bandwidth +inf.0))
     (bounded-format "bandwidth: expected a finite real of more than 0, got ~e" bandwidth)]
    [(not (hash-has-key? kernel-codes kernel)) (choice-problem 'kernel kernel-codes kernel)]
    [(flonum-problem 'rtol rtol)]
    [(not (<= 0.0 rtol 1.0)) (bounded-format "rtol: expected a real from 0 to 1, got ~e" rtol)]
    [else #f]))

(define-hyperparameters kernel-density-params
  [bandwidth 1.0]
  [kernel 'gaussian]
  [rtol 0])

(define kernel-codes (hasheq 'gaussian 0 'tophat 1 'epanechnikov 2 'exponential 3 'linear 4))

(define-native mlpackrkt-density-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-density-free (_fun _pointer -> _void))

(define-native mlpackrkt-density-rows
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-density-rebuild
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define density-tree-codec
  (rows-tree-codec "a density tree"
                   16
                   mlpackrkt-density-free
                   mlpackrkt-density-rows
                   mlpackrkt-density-rebuild))

(define-native
 mlpackrkt-density-log
 (_fun #:blocking? #t _pointer _pointer _pointer _int64 _int64 _double _double _double _pointer
       -> _int))

(define (bandwidth-for who bandwidth rows cols)
  (define power (/ -1.0 (+ cols 4)))
  (match bandwidth
    ['scott (expt (* 1.0 rows) power)]
    ['silverman (expt (* 0.25 rows (+ cols 2)) power)]
    [(? real?)
     #:when (< 0.0 (real->double-flonum bandwidth) +inf.0)
     (real->double-flonum bandwidth)]
    [_
     (raise-mlpack who
                   "bandwidth: expected a finite real of more than 0, scott or silverman, got ~e"
                   bandwidth)]))

(define/who (kernel-density-fit who X #:hyperparameters kernel-density-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define resolved (bandwidth-for who bandwidth rows cols))
  (choice-code who 'kernel kernel-codes kernel)
  (check-fraction who 'rtol rtol)
  (define tree (fit-rows-tree who mlpackrkt-density-free mlpackrkt-density-fit X))
  (define tolerance (real->double-flonum rtol))
  (check-fields who kernel-density-problem tree rows cols resolved kernel tolerance)
  (kernel-density-result tree rows cols resolved kernel tolerance))

(define (log-densities who result X)
  (check-result who 'kernel-density-result kernel-density-result? result)
  (match-define (kernel-density-result tree fitted cols bandwidth kernel rtol) result)
  (check-width who 'X X cols)
  (define rows (host-matrix-rows X))
  (define densities (blank-vector rows 'float64))
  (define log-weight (- (+ (log fitted) (log-kernel-integral kernel cols) (* cols (log bandwidth)))))
  (call-native who
               (lambda (call)
                 (mlpackrkt-density-log call
                                        (native-model-pointer (rows-tree-model tree))
                                        (host-matrix-memory X)
                                        rows
                                        (hash-ref kernel-codes kernel)
                                        bandwidth
                                        rtol
                                        (real->double-flonum log-weight)
                                        (host-vector-memory densities))))
  densities)

(define/who (kernel-density-score-samples who result X) (log-densities who result X))

(define/who (kernel-density-score who result X)
  (apply + (host-vector->list (log-densities who result X))))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (provide kernel-density-result)
  (define-model-kind kernel-density-kind
                     kernel-density-result
                     #:problem kernel-density-problem
                     [tree (codec density-tree-codec)]
                     [n-samples-fit count]
                     [n-features-in count]
                     [bandwidth flonum]
                     [kernel symbol]
                     [rtol flonum]))
