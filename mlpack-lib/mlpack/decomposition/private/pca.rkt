#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->list
                  host-vector-memory
                  list->host-vector
                  matrix-prefix)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars check-count check-matrix check-result)
         (only-in racket/list drop take)
         (only-in "projection.rkt" project reconstruct))

(provide pca-fit
         pca-fit-transform
         pca-inverse-transform
         pca-params
         pca-transform)

(define-result
 pca-result
 (components explained-variance explained-variance-ratio singular-values mean noise-variance))

(define-hyperparameters pca-params
  [n-components #f])

(define-native mlpackrkt-pca-fit
               (_fun #:blocking? #t _pointer _pointer _int64 _int64 _pointer _pointer _pointer
                     -> _int))

(define (check-components who n-components most)
  (cond
    [(not n-components) (void)]
    [(flonum? n-components)
     (unless (< 0.0 n-components 1.0)
       (raise-mlpack who
                     "n-components: expected a float between 0 and 1, or an exact integer, got ~e"
                     n-components))]
    [else (check-count who 'n-components n-components #:most most)]))

(define (components-for share ratios)
  (for/fold ([explained 0.0]
             [kept 0]
             #:result kept)
            ([ratio (in-list ratios)]
             #:break (> explained share))
    (values (+ explained ratio) (add1 kept))))

(define (fit who X n-components)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define most (min rows cols))
  (check-components who n-components most)
  (define components (blank-matrix most cols))
  (define explained-variance (blank-vector most 'float64))
  (define mean (blank-vector cols 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-pca-fit call
                                    (host-matrix-memory X)
                                    rows
                                    cols
                                    (host-matrix-memory components)
                                    (host-vector-memory explained-variance)
                                    (host-vector-memory mean))))
  (define variances (host-vector->list explained-variance))
  (define total (apply + variances))
  (define ratios (map (lambda (variance) (/ variance total)) variances))
  (define kept
    (if (flonum? n-components)
        (components-for n-components ratios)
        (or n-components most)))
  (define left-out (drop variances kept))
  (define (kept-vector xs)
    (list->host-vector (take xs kept) #:dtype 'float64))
  (pca-result (matrix-prefix components kept)
              (kept-vector variances)
              (kept-vector ratios)
              (kept-vector (map (lambda (variance) (sqrt (* variance (sub1 rows)))) variances))
              mean
              (if (null? left-out)
                  0.0
                  (/ (apply + left-out) (length left-out)))))

(define (transform who result X)
  (check-result who 'pca-result pca-result? result)
  (project who X (pca-result-components result) (pca-result-mean result)))

(define/who (pca-fit who X #:hyperparameters pca-params) (fit who X n-components))

(define/who (pca-transform who result X) (transform who result X))

(define/who (pca-inverse-transform who result X)
  (check-result who 'pca-result pca-result? result)
  (reconstruct who X (pca-result-components result) (pca-result-mean result)))

(define/who (pca-fit-transform who X #:hyperparameters pca-params)
  (define result (fit who X n-components))
  (values result (transform who result X)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind pca-kind
                     pca-result
                     [components float64-matrix]
                     [explained-variance float64-vector]
                     [explained-variance-ratio float64-vector]
                     [singular-values float64-vector]
                     [mean float64-vector]
                     [noise-variance flonum]))
