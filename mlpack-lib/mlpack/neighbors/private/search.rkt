#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer _void)
         (only-in mlpack/core/private/array blank-matrix host-matrix-memory host-matrix-rows)
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model native-model-pointer)
         (only-in mlpack/core/private/rows-tree
                  fit-rows-tree
                  read-rows-tree
                  rows-tree-cols
                  rows-tree-model
                  rows-tree-rows
                  tree-shape-problem
                  write-rows-tree)
         (only-in mlpack/core/private/saved
                  codec
                  codec-read
                  codec-write
                  raise-expected
                  raise-problem
                  symbol-codec)
         (only-in mlpack/core/private/scalars check-count check-width choice-code choice-problem)
         (only-in racket/match match-define))

(provide check-neighbors
         fit-search-tree
         fitted-shape-problem
         query-count
         ranked
         search
         search-tree-codec
         search-tree-cols
         search-tree-rows)

(struct search-tree (metric tree))

(define metric-codes (hasheq 'euclidean 0 'manhattan 1 'chebyshev 2 'cosine 3))

(define-native mlpackrkt-neighbors-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-neighbors-free (_fun _pointer -> _void))

(define-native mlpackrkt-neighbors-rows
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-neighbors-rebuild
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-neighbors-ranked
               (_fun #:blocking? #t _pointer _pointer _pointer _int64 _int64 _int64 _pointer _pointer
                     -> _int))

(define (search-tree-rows tree)
  (rows-tree-rows (search-tree-tree tree)))

(define (search-tree-cols tree)
  (rows-tree-cols (search-tree-tree tree)))

(define (fit-search-tree who X metric)
  (define code (choice-code who 'metric metric-codes metric))
  (define (fit call x rows cols fitted)
    (mlpackrkt-neighbors-fit call x rows cols code fitted))
  (search-tree metric (fit-rows-tree who mlpackrkt-neighbors-free fit X)))

(define (check-search-tree who where v)
  (unless (search-tree? v)
    (raise-expected who where "a search tree" v)))

(define (write-search-tree who tree out)
  (match-define (search-tree metric rows) tree)
  ((codec-write symbol-codec) who metric out)
  (write-rows-tree who mlpackrkt-neighbors-rows rows out))

(define (read-search-tree who in)
  (define metric ((codec-read symbol-codec) who in))
  (define code
    (hash-ref metric-codes
              metric
              (lambda () (raise-problem who "~a" (choice-problem 'metric metric-codes metric)))))
  (define (rebuild call x rows cols cell)
    (mlpackrkt-neighbors-rebuild call x rows cols code cell))
  (search-tree metric (read-rows-tree who mlpackrkt-neighbors-free rebuild in)))

(define (fitted-shape-problem tree n-samples-fit n-features-in)
  (if (search-tree? tree)
      (tree-shape-problem (search-tree-tree tree) n-samples-fit n-features-in)
      (bounded-format "tree: expected a search tree, got ~e" tree)))

(define search-tree-codec
  (codec "a search tree" 24 check-search-tree write-search-tree read-search-tree))

(define (query-count who tree X)
  (cond
    [X
     (check-width who 'X X (search-tree-cols tree))
     (host-matrix-rows X)]
    [else (search-tree-rows tree)]))

(define (search who tree X entry . arguments)
  (call-native who
               (lambda (call)
                 (apply entry
                        call
                        (native-model-pointer (rows-tree-model (search-tree-tree tree)))
                        (and X (host-matrix-memory X))
                        arguments))))

(define (check-neighbors who n-neighbors most [kind "fitted rows"])
  (check-count who 'n-neighbors n-neighbors)
  (unless (<= n-neighbors most)
    (raise-mlpack who "n-neighbors: expected at most ~a, the ~a, got ~a" most kind n-neighbors)))

(define (ranked who tree X n-neighbors #:furthest? [furthest? #f])
  (define rows (query-count who tree X))
  (define fitted (search-tree-rows tree))
  (if X
      (check-neighbors who n-neighbors fitted)
      (check-neighbors who n-neighbors (sub1 fitted) "other fitted rows"))
  (define distances (blank-matrix rows n-neighbors))
  (define indices (blank-matrix rows n-neighbors 'int64))
  (search who
          tree
          X
          mlpackrkt-neighbors-ranked
          rows
          n-neighbors
          (if furthest? 1 0)
          (host-matrix-memory distances)
          (host-matrix-memory indices))
  (values distances indices))
