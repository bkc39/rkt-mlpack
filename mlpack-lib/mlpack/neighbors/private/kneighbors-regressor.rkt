#lang racket/base

(require (only-in mlpack/core/private/array
                  column->vector
                  host-matrix-cols
                  host-matrix-ref
                  host-matrix-rows
                  host-matrix?
                  host-vector->float64
                  host-vector?
                  vector->column)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/scalars check-finite-matrix check-matrix check-result)
         (only-in racket/match match)
         (only-in "averages.rkt" fit-averages neighbor-averages))

(provide kneighbors-regressor-fit
         kneighbors-regressor-params
         kneighbors-regressor-predict)

(define-result kneighbors-regressor-result
               (averages vector? n-samples-fit n-features-in)
               #:public (n-samples-fit n-features-in))

(define-hyperparameters kneighbors-regressor-params
  [n-neighbors 5]
  [weights 'uniform]
  [metric 'euclidean])

(define (y->targets who y rows)
  (define targets
    (match y
      [(? host-vector?) (vector->column (host-vector->float64 y))]
      [(? host-matrix?)
       (check-matrix who 'y y)
       y]
      [_ (raise-mlpack who "y: expected a host-vector or a host-matrix, got ~e" y)]))
  (unless (= (host-matrix-rows targets) rows)
    (raise-mlpack who "y: expected ~a rows, got ~a" rows (host-matrix-rows targets)))
  (check-finite-matrix who 'y targets)
  targets)

(define (matrix->terms m)
  (for/vector #:length (host-matrix-rows m)
              ([row (in-range (host-matrix-rows m))])
    (for/list ([column (in-range (host-matrix-cols m))])
      (cons column (host-matrix-ref m row column)))))

(define/who (kneighbors-regressor-fit who X y #:hyperparameters kneighbors-regressor-params)
  (check-matrix who 'X X)
  (define targets (y->targets who y (host-matrix-rows X)))
  (define width (host-matrix-cols targets))
  (kneighbors-regressor-result
   (fit-averages who X (matrix->terms targets) width n-neighbors weights metric)
   (host-vector? y)
   (host-matrix-rows X)
   (host-matrix-cols X)))

(define/who (kneighbors-regressor-predict who result [X #f])
  (check-result who 'kneighbors-regressor-result kneighbors-regressor-result? result)
  (define averages (neighbor-averages who (kneighbors-regressor-result-averages result) X))
  (if (kneighbors-regressor-result-vector? result)
      (column->vector averages)
      averages))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in "averages.rkt" averages-codec averages-terms averages-tree averages-width)
           (only-in "search.rkt" fitted-shape-problem))
  (define (targets? row-terms width)
    (and (= (length row-terms) width)
         (for/and ([term (in-list row-terms)]
                   [column (in-naturals)])
           (match term
             [(cons held _) (= held column)]))))
  (define (kneighbors-regressor-problem fitted vector? n-samples-fit n-features-in)
    (define terms (averages-terms fitted))
    (define width (averages-width fitted))
    (define unheld
      (for/first ([row-terms (in-vector terms)]
                  [row (in-naturals)]
                  #:unless (targets? row-terms width))
        (format "averages: row ~a does not hold the ~a targets" row width)))
    (define infinite
      (for*/first ([(row-terms row) (in-parallel terms (in-naturals))]
                   [term (in-list row-terms)]
                   #:unless (rational? (cdr term)))
        (format "averages: expected finite values, got ~a at row ~a, column ~a"
                (cdr term)
                row
                (car term))))
    (cond
      [(fitted-shape-problem (averages-tree fitted) n-samples-fit n-features-in)]
      [(and vector? (not (= width 1)))
       (format "averages: expected 1 column for vector targets, got ~a" width)]
      [unheld]
      [infinite]
      [else #f]))
  (define-model-kind kneighbors-regressor-kind
                     kneighbors-regressor-result
                     #:problem kneighbors-regressor-problem
                     [averages (codec averages-codec)]
                     [vector? boolean]
                     [n-samples-fit count]
                     [n-features-in count]))
