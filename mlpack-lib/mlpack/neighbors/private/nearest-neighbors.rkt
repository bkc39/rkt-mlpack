#lang racket/base

(require (only-in ffi/unsafe _double _fun _int _int64 _pointer _void)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector-memory
                  host-vector-ref
                  vector-slice)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model fit-native-model native-model-pointer)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-matrix
                  check-nonnegative
                  check-result
                  check-width
                  choice-code))

(provide nearest-neighbors-fit
         nearest-neighbors-kfurthest
         nearest-neighbors-kneighbors
         nearest-neighbors-params
         nearest-neighbors-radius-neighbors
         nearest-neighbors-result-n-features-in
         nearest-neighbors-result-n-samples-fit
         nearest-neighbors-result?)

(struct nearest-neighbors-result (model n-samples-fit n-features-in n-neighbors radius))

(define-hyperparameters nearest-neighbors-params
  [n-neighbors 5]
  [radius 1.0]
  [metric 'euclidean])

(define metric-codes (hasheq 'euclidean 0 'manhattan 1 'chebyshev 2 'cosine 3))

(define-native mlpackrkt-neighbors-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _int64 _pointer -> _int))

(define-native mlpackrkt-neighbors-free (_fun _pointer -> _void))

(define-native mlpackrkt-neighbors-ranked
               (_fun #:blocking? #t _pointer _pointer _pointer _int64 _int64 _int64 _pointer _pointer
                     -> _int))

(define-native mlpackrkt-neighbors-count-within
               (_fun #:blocking? #t _pointer _pointer _pointer _int64 _double _pointer -> _int))

(define-native
 mlpackrkt-neighbors-within
 (_fun #:blocking? #t _pointer _pointer _pointer _int64 _double _pointer _pointer _pointer -> _int))

;; The rows and their order, and a box per column for every seven rows or so.
(define (model-size rows cols)
  (* 16 rows (+ cols 3)))

(define/who (nearest-neighbors-fit who X #:hyperparameters nearest-neighbors-params)
  (check-matrix who 'X X)
  (check-count who 'n-neighbors n-neighbors)
  (check-nonnegative who 'radius radius)
  (define metric-code (choice-code who 'metric metric-codes metric))
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define model
    (fit-native-model
     who
     mlpackrkt-neighbors-free
     (model-size rows cols)
     (lambda (call fitted)
       (mlpackrkt-neighbors-fit call (host-matrix-memory X) rows cols metric-code fitted))))
  (nearest-neighbors-result model rows cols n-neighbors (real->double-flonum radius)))

(define (query-count who result X)
  (check-result who "nearest-neighbors-result" nearest-neighbors-result? result)
  (cond
    [X
     (check-width who 'X X (nearest-neighbors-result-n-features-in result))
     (host-matrix-rows X)]
    [else (nearest-neighbors-result-n-samples-fit result)]))

(define (search who result X entry . arguments)
  (call-native who
               (lambda (call)
                 (apply entry
                        call
                        (native-model-pointer (nearest-neighbors-result-model result))
                        (and X (host-matrix-memory X))
                        arguments))))

(define (check-neighbors who n-neighbors most kind)
  (check-count who 'n-neighbors n-neighbors)
  (unless (<= n-neighbors most)
    (raise-mlpack who "n-neighbors: expected at most ~a, the ~a, got ~a" most kind n-neighbors)))

(define (ranked who result X n-neighbors furthest)
  (define rows (query-count who result X))
  (define k (or n-neighbors (nearest-neighbors-result-n-neighbors result)))
  (define fitted (nearest-neighbors-result-n-samples-fit result))
  (if X
      (check-neighbors who k fitted "fitted rows")
      (check-neighbors who k (sub1 fitted) "other fitted rows"))
  (define distances (blank-matrix rows k))
  (define indices (blank-matrix rows k 'int64))
  (search who
          result
          X
          mlpackrkt-neighbors-ranked
          rows
          k
          furthest
          (host-matrix-memory distances)
          (host-matrix-memory indices))
  (values distances indices))

(define/who (nearest-neighbors-kneighbors who result [X #f] #:n-neighbors [n-neighbors #f])
  (ranked who result X n-neighbors 0))

(define/who (nearest-neighbors-kfurthest who result [X #f] #:n-neighbors [n-neighbors #f])
  (ranked who result X n-neighbors 1))

(define/who (nearest-neighbors-radius-neighbors who result [X #f] #:radius [radius #f])
  (define rows (query-count who result X))
  (define limit (or radius (nearest-neighbors-result-radius result)))
  (check-nonnegative who 'radius limit)
  (define starts (blank-vector (add1 rows) 'int64))
  (define (search-within entry . results)
    (apply search
           who
           result
           X
           entry
           rows
           (real->double-flonum limit)
           (host-vector-memory starts)
           (map host-vector-memory results)))
  (search-within mlpackrkt-neighbors-count-within)
  (define total (host-vector-ref starts rows))
  (define distances (blank-vector total 'float64))
  (define indices (blank-vector total 'int64))
  (search-within mlpackrkt-neighbors-within distances indices)
  (define (by-row found)
    (for/vector #:length rows
                ([row (in-range rows)])
      (define start (host-vector-ref starts row))
      (vector-slice found start (- (host-vector-ref starts (add1 row)) start))))
  (values (by-row distances) (by-row indices)))
