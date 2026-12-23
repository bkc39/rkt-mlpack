#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer _void)
         (only-in mlpack/core/private/array
                  blank-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model
                  fit-native-model
                  native-model-pointer
                  search-tree-bytes)
         (only-in mlpack/core/private/saved
                  codec
                  codec-read
                  codec-write
                  float64-matrix-codec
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

(struct search-tree (model rows cols metric))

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

(define (fit-search-tree who X metric)
  (define metric-code (choice-code who 'metric metric-codes metric))
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define (fit call fitted)
    (mlpackrkt-neighbors-fit call (host-matrix-memory X) rows cols metric-code fitted))
  (search-tree (fit-native-model who mlpackrkt-neighbors-free (search-tree-bytes rows cols) fit)
               rows
               cols
               metric))

(define (check-search-tree who where v)
  (unless (search-tree? v)
    (raise-expected who where "a search tree" v)))

(define (write-search-tree who tree out)
  (match-define (search-tree model rows cols metric) tree)
  (define x (blank-matrix rows cols))
  (call-native who
               (lambda (call)
                 (mlpackrkt-neighbors-rows call
                                           (native-model-pointer model)
                                           rows
                                           cols
                                           (host-matrix-memory x))))
  ((codec-write symbol-codec) who metric out)
  ((codec-write float64-matrix-codec) who x out))

(define (read-search-tree who in)
  (define metric ((codec-read symbol-codec) who in))
  (define code
    (hash-ref metric-codes
              metric
              (lambda () (raise-problem who "~a" (choice-problem 'metric metric-codes metric)))))
  (define x ((codec-read float64-matrix-codec) who in))
  (define rows (host-matrix-rows x))
  (define cols (host-matrix-cols x))
  (unless (and (positive? rows) (positive? cols))
    (raise-problem who "rows: expected at least 1 row and 1 column, got ~a by ~a" rows cols))
  (define (rebuild call cell)
    (mlpackrkt-neighbors-rebuild call (host-matrix-memory x) rows cols code cell))
  (search-tree (fit-native-model who
                                 mlpackrkt-neighbors-free
                                 (search-tree-bytes rows cols)
                                 rebuild
                                 #:refuse (lambda (message) (raise-problem who "~a" message)))
               rows
               cols
               metric))

(define (fitted-shape-problem tree n-samples-fit n-features-in)
  (define rows (search-tree-rows tree))
  (define cols (search-tree-cols tree))
  (cond
    [(not (= n-samples-fit rows))
     (format "n-samples-fit: expected the tree's ~a rows, got ~a" rows n-samples-fit)]
    [(not (= n-features-in cols))
     (format "n-features-in: expected the tree's ~a columns, got ~a" cols n-features-in)]
    [else #f]))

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
                        (native-model-pointer (search-tree-model tree))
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
