#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-float64-vector check-length check-matrix))

(provide project
         reconstruct)

(define-native mlpackrkt-project
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _int64 _pointer _pointer
                     -> _int))

(define-native mlpackrkt-reconstruct
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _int64 _pointer _pointer
                     -> _int))

(define (apply-components who entry X from-cols to-cols components mean)
  (check-matrix who 'X X)
  (unless (= (host-matrix-cols X) from-cols)
    (raise-mlpack who "X: expected ~a columns, got ~a" from-cols (host-matrix-cols X)))
  (define rows (host-matrix-rows X))
  (define out (blank-matrix rows to-cols))
  (call-native who
               (lambda (call)
                 (entry call
                        (host-matrix-memory X)
                        rows
                        from-cols
                        (host-matrix-memory components)
                        to-cols
                        (and mean (host-vector-memory mean))
                        (host-matrix-memory out))))
  out)

(define (check-components who components mean)
  (check-matrix who "result: components" components)
  (when mean
    (check-float64-vector who "result: mean" mean)
    (check-length who "result: mean" mean (host-matrix-cols components))))

(define (project who X components [mean #f])
  (check-components who components mean)
  (apply-components who
                    mlpackrkt-project
                    X
                    (host-matrix-cols components)
                    (host-matrix-rows components)
                    components
                    mean))

(define (reconstruct who X components [mean #f])
  (check-components who components mean)
  (apply-components who
                    mlpackrkt-reconstruct
                    X
                    (host-matrix-rows components)
                    (host-matrix-cols components)
                    components
                    mean))
