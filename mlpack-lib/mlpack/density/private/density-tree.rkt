#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer _void)
         (only-in mlpack/core/private/array host-matrix-cols host-matrix-memory host-matrix-rows)
         (only-in mlpack/core/private/native define-native)
         (only-in mlpack/core/private/native-model
                  fit-native-model
                  read-tree-rows
                  search-tree-bytes
                  write-tree-rows)
         (only-in mlpack/core/private/saved codec raise-expected)
         (only-in racket/match match-define))

(provide density-tree-codec
         density-tree-cols
         density-tree-model
         density-tree-rows
         fit-density-tree)

(struct density-tree (model rows cols))

(define-native mlpackrkt-density-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-density-free (_fun _pointer -> _void))

(define-native mlpackrkt-density-rows
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-density-rebuild
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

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

(define (write-density-tree who tree out)
  (match-define (density-tree model rows cols) tree)
  (write-tree-rows who mlpackrkt-density-rows model rows cols out))

(define (read-density-tree who in)
  (define-values (model rows cols)
    (read-tree-rows who mlpackrkt-density-free mlpackrkt-density-rebuild in))
  (density-tree model rows cols))

(define density-tree-codec
  (codec "a density tree" 16 check-density-tree write-density-tree read-density-tree))
