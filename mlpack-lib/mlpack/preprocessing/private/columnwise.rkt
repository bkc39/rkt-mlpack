#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-dtype
                  host-vector-length
                  host-vector-memory
                  host-vector?)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-matrix))

(provide multiply-add
         subtract-divide)

(define-native mlpackrkt-multiply-add
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _pointer _pointer
                     -> _int))

(define-native mlpackrkt-subtract-divide
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _pointer _pointer
                     -> _int))

(define (check-fitted who v X)
  (unless (and (host-vector? v) (eq? (host-vector-dtype v) 'float64))
    (raise-mlpack who "result: expected a float64 host-vector, got ~e" v))
  (unless (= (host-vector-length v) (host-matrix-cols X))
    (raise-mlpack who
                  "X: expected the ~a columns of the fit, got ~a"
                  (host-vector-length v)
                  (host-matrix-cols X))))

(define (change-columns who entry X first-vector second-vector)
  (check-matrix who 'X X)
  (for ([v (in-list (list first-vector second-vector))]
        #:when v)
    (check-fitted who v X))
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define changed (blank-matrix rows cols))
  (call-native who
               (lambda (call)
                 (entry call
                        (host-matrix-memory X)
                        rows
                        cols
                        (and first-vector (host-vector-memory first-vector))
                        (and second-vector (host-vector-memory second-vector))
                        (host-matrix-memory changed))))
  changed)

;; X * factor + term and (X - term) / divisor, column by column. #f leaves a step out.
(define (multiply-add who X factor term)
  (change-columns who mlpackrkt-multiply-add X factor term))

(define (subtract-divide who X term divisor)
  (change-columns who mlpackrkt-subtract-divide X term divisor))
