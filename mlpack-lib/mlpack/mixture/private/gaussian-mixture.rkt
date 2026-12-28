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
                  host-vector-length
                  host-vector-memory
                  host-vector-ref
                  vector-prefix)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-matrix
                  check-nonnegative
                  check-result
                  check-width
                  choice-code
                  count-problem
                  float64-matrix?
                  float64-vector?)
         (only-in racket/math nan?)
         (only-in "gaussians.rkt"
                  _gaussians-pointer
                  block->covariances
                  call-with-gaussians
                  copied-block
                  gaussians-problem))

(provide gaussian-mixture-fit
         gaussian-mixture-params
         gaussian-mixture-predict
         gaussian-mixture-predict-proba
         gaussian-mixture-sample
         gaussian-mixture-score-samples)

(define-result gaussian-mixture-result
               (weights means covariances converged n-iter lower-bound)
               #:problem gaussian-mixture-problem)

(define (gaussian-mixture-problem weights means covariances converged n-iter lower-bound)
  (cond
    [(not (and (float64-vector? weights)
               (float64-matrix? means)
               (boolean? converged)
               (exact-integer? n-iter)
               (flonum? lower-bound)))
     "expected float64 arrays, a boolean, a count and a flonum"]
    [(gaussians-problem weights means covariances)]
    [(count-problem 'n-iter n-iter #:least 0)]
    [(nan? lower-bound) "lower-bound: expected a number, got +nan.0"]
    [else #f]))

(define (components-of result)
  (host-vector-length (gaussian-mixture-result-weights result)))

(define (width-of result)
  (host-matrix-cols (gaussian-mixture-result-means result)))

(define (type-of result)
  (if (host-matrix? (gaussian-mixture-result-covariances result)) 'diag 'full))

(define-hyperparameters gaussian-mixture-params
  [warm-start #f]
  [n-components
   (if (gaussian-mixture-result? warm-start)
       (components-of warm-start)
       1)]
  [covariance-type
   (if (gaussian-mixture-result? warm-start)
       (type-of warm-start)
       'full)]
  [tol 1e-3]
  [reg-covar 1e-6]
  [max-iter 100]
  [random-state 0])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-components _int64]
   [diagonal _int64]
   [max-iter _int64]
   [random-state _int64]
   [given _int64]
   [tol _double]
   [reg-covar _double])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-gaussian-mixture-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer _pointer
       -> _int))

(define-native
 mlpackrkt-gaussian-mixture-predict
 (_fun #:blocking? #t _pointer _gaussians-pointer _pointer _int64 _int64 _pointer _pointer _pointer
       -> _int))

(define-native mlpackrkt-gaussian-mixture-sample
               (_fun #:blocking? #t _pointer _gaussians-pointer _int64 _int64 _pointer _pointer
                     -> _int))

(define type-codes (hasheq 'full 0 'diag 1))

(define (check-shape who rows cols)
  (when (< rows 2)
    (raise-mlpack who "X: expected at least 2 rows, got ~a" rows))
  (when (< cols 1)
    (raise-mlpack who "X: expected at least 1 column, got ~a" cols)))

(define (check-components who warm-start n-components rows)
  (when warm-start
    (define components (components-of warm-start))
    (unless (equal? n-components components)
      (raise-mlpack who
                    "n-components: expected ~a, the components of warm-start, got ~e"
                    components
                    n-components)))
  (check-count who 'n-components n-components #:most rows))

(define (check-type who warm-start covariance-type)
  (define code (choice-code who 'covariance-type type-codes covariance-type))
  (when (and warm-start (not (eq? covariance-type (type-of warm-start))))
    (raise-mlpack who
                  "covariance-type: expected ~a, the type of warm-start, got ~a"
                  (type-of warm-start)
                  covariance-type))
  code)

(define/who (gaussian-mixture-fit who X #:hyperparameters gaussian-mixture-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (check-shape who rows cols)
  (when warm-start
    (unless (gaussian-mixture-result? warm-start)
      (raise-mlpack who "warm-start: expected a gaussian-mixture-result or #f, got ~e" warm-start))
    (check-width who 'X X (width-of warm-start)))
  (check-components who warm-start n-components rows)
  (define type-code (check-type who warm-start covariance-type))
  (check-nonnegative who 'tol tol)
  (check-nonnegative who 'reg-covar reg-covar)
  (check-count who 'max-iter max-iter #:least 0)
  (check-count who 'random-state random-state #:least 0)
  (define diagonal? (eq? covariance-type 'diag))
  (define options
    (make-options rows
                  cols
                  n-components
                  type-code
                  max-iter
                  random-state
                  (if warm-start 1 0)
                  (real->double-flonum tol)
                  (real->double-flonum reg-covar)))
  (define weights
    (if warm-start
        (vector-prefix (gaussian-mixture-result-weights warm-start) n-components)
        (blank-vector n-components 'float64)))
  (define means
    (if warm-start
        (copy-matrix (gaussian-mixture-result-means warm-start))
        (blank-matrix n-components cols)))
  (define block
    (if warm-start
        (copied-block (gaussian-mixture-result-covariances warm-start))
        (blank-matrix n-components
                      (if diagonal?
                          cols
                          (* cols cols)))))
  (define lower-bound (blank-vector 1 'float64))
  (define steps+converged (blank-vector 2 'int64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-gaussian-mixture-fit call
                                                 options
                                                 (host-matrix-memory X)
                                                 (host-vector-memory weights)
                                                 (host-matrix-memory means)
                                                 (host-matrix-memory block)
                                                 (host-vector-memory lower-bound)
                                                 (host-vector-memory steps+converged))))
  (define fields
    (list weights
          means
          (block->covariances block cols #:diagonal? diagonal?)
          (= (host-vector-ref steps+converged 1) 1)
          (host-vector-ref steps+converged 0)
          (host-vector-ref lower-bound 0)))
  (apply check-fields who gaussian-mixture-problem fields)
  (apply gaussian-mixture-result fields))

(define (call-with-result who result entry)
  (call-with-gaussians who
                       (gaussian-mixture-result-weights result)
                       (gaussian-mixture-result-means result)
                       (gaussian-mixture-result-covariances result)
                       entry))

(define (check-fitted who result)
  (check-result who 'gaussian-mixture-result gaussian-mixture-result? result))

(define (check-asked who result X)
  (check-fitted who result)
  (check-width who 'X X (width-of result)))

(define (assess who
                result
                X
                #:labels [labels #f]
                #:probabilities [probabilities #f]
                #:log-densities [log-densities #f])
  (call-with-result who
                    result
                    (lambda (call gaussians)
                      (mlpackrkt-gaussian-mixture-predict
                       call
                       gaussians
                       (host-matrix-memory X)
                       (host-matrix-rows X)
                       (host-matrix-cols X)
                       (and labels (host-vector-memory labels))
                       (and probabilities (host-matrix-memory probabilities))
                       (and log-densities (host-vector-memory log-densities))))))

(define/who (gaussian-mixture-predict who result X)
  (check-asked who result X)
  (define labels (blank-vector (host-matrix-rows X) 'int64))
  (assess who result X #:labels labels)
  labels)

(define/who (gaussian-mixture-predict-proba who result X)
  (check-asked who result X)
  (define probabilities (blank-matrix (host-matrix-rows X) (components-of result)))
  (assess who result X #:probabilities probabilities)
  probabilities)

(define/who (gaussian-mixture-score-samples who result X)
  (check-asked who result X)
  (define log-densities (blank-vector (host-matrix-rows X) 'float64))
  (assess who result X #:log-densities log-densities)
  log-densities)

(define/who (gaussian-mixture-sample who result [n-samples 1] #:random-state [random-state 0])
  (check-fitted who result)
  (check-count who 'n-samples n-samples)
  (check-count who 'random-state random-state #:least 0)
  (define rows (blank-matrix n-samples (width-of result)))
  (define components (blank-vector n-samples 'int64))
  (call-with-result who
                    result
                    (lambda (call gaussians)
                      (mlpackrkt-gaussian-mixture-sample call
                                                         gaussians
                                                         random-state
                                                         n-samples
                                                         (host-matrix-memory rows)
                                                         (host-vector-memory components))))
  (values rows components))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in "gaussians.rkt" covariances-codec))
  (define-model-kind gaussian-mixture-kind
                     gaussian-mixture-result
                     #:problem gaussian-mixture-problem
                     [weights float64-vector]
                     [means float64-matrix]
                     [covariances (codec covariances-codec)]
                     [converged boolean]
                     [n-iter count]
                     [lower-bound flonum]))
