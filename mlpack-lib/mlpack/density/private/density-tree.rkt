#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer _void)
         (only-in mlpack/core/private/array host-matrix-cols host-matrix-memory host-matrix-rows)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native define-native)
         (only-in mlpack/core/private/native-model fit-native-model search-tree-bytes)
         (only-in mlpack/core/private/saved codec raise-expected))

(provide density-tree-codec
         density-tree-cols
         density-tree-model
         density-tree-rows
         fit-density-tree)

(struct density-tree (model rows cols))

(define-native mlpackrkt-density-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-density-free (_fun _pointer -> _void))

(define (fit-density-tree who X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define (fit call fitted)
    (mlpackrkt-density-fit call (host-matrix-memory X) rows cols fitted))
  (density-tree (fit-native-model who mlpackrkt-density-free (search-tree-bytes rows cols) fit)
                rows
                cols))

(define (check-density-tree who where v)
  (unless (density-tree? v)
    (raise-expected who where "a density tree" v)))

(define (write-density-tree who _tree _out)
  (raise-mlpack who "unimplemented"))

(define (read-density-tree who _in)
  (raise-mlpack who "unimplemented"))

(define density-tree-codec
  (codec "a density tree" 16 check-density-tree write-density-tree read-density-tree))
