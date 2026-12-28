#lang racket/base

(require mlpack
         (only-in mlpack/core/private/hyperparameters absent)
         (only-in mlpack/core/private/labels labels-classes)
         mlpack/extras
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model)
                  [gaussian-nb-result assembled])
         (only-in racket/list last split-at)
         (only-in racket/match match match-define)
         (only-in racket/math sqr)
         rackunit
         (only-in "model-probes.rkt" ->data)
         (only-in "twin.rkt" check-relative))

(provide batch-fits
         check-same-fit
         exact-statistics
         exact-variance
         (struct-out fields)
         fields-of
         fit-batches
         fit-rows)

(struct fields (classes counts theta raw-var epsilon var-smoothing priors) #:transparent)

(define (fields-of m)
  (match m
    [(assembled labels class-count theta raw-var epsilon var-smoothing priors)
     (apply fields
            (labels-classes labels)
            (map ->data (list class-count theta raw-var epsilon var-smoothing priors)))]))

(define (fit-rows rows y)
  (gaussian-nb-fit (list*->host-matrix rows) y))

;; The fits after each batch. ends counts the rows up to the end of each.
(define (batch-fits rows
                    y
                    ends
                    #:weights [weights #f]
                    #:after [start #f]
                    #:var-smoothing [var-smoothing absent])
  (for/fold ([result start]
             [place 0]
             [rows rows]
             [y y]
             [weights weights]
             [fits '()]
             #:result (reverse fits))
            ([end (in-list ends)])
    (define n (- end place))
    (define-values (batch later) (split-at rows n))
    (define-values (batch-y later-y) (split-at y n))
    (define-values (batch-weights later-weights)
      (if weights
          (split-at weights n)
          (values #f #f)))
    (define next
      (gaussian-nb-partial-fit result
                               (list*->host-matrix batch)
                               batch-y
                               #:sample-weight (and batch-weights (list->host-vector batch-weights))
                               #:var-smoothing var-smoothing))
    (values next end later later-y later-weights (cons next fits))))

(define (fit-batches rows y ends #:weights [weights #f] #:after [start #f])
  (last (batch-fits rows y ends #:weights weights #:after start)))

(define (largest-ratio theta raw-var)
  (for*/fold ([largest 0.0])
             ([(means variances) (in-parallel (in-list theta) (in-list raw-var))]
              [(mean variance) (in-parallel (in-list means) (in-list variances))]
              #:when (positive? variance))
    (max largest (/ (abs mean) (sqrt variance)))))

;; Rounding a mean costs a variance digits in proportion to the mean over the deviation.
(define (tolerance-for want)
  (match-define (fields _ _ theta raw-var _ _ _) (fields-of want))
  (+ 1e-13 (* 1e-15 (largest-ratio theta raw-var))))

(define (check-same-fit got want #:tolerance [tolerance (tolerance-for want)])
  (match-define (fields classes counts theta raw-var epsilon _ _) (fields-of got))
  (match-define (fields want-classes want-counts want-theta want-raw-var want-epsilon _ _)
    (fields-of want))
  (check-equal? classes want-classes)
  (check-equal? counts want-counts)
  (for ([means (in-list theta)]
        [want-means (in-list want-theta)]
        [want-variances (in-list want-raw-var)])
    (for ([mean (in-list means)]
          [want-mean (in-list want-means)]
          [want-variance (in-list want-variances)])
      (check-within mean want-mean (* 1e-13 (max (abs want-mean) (sqrt want-variance))))))
  (check-relative raw-var want-raw-var tolerance)
  (check-relative (list epsilon) (list want-epsilon) tolerance))

;; The weighted mean and variance of xs, exact rationals.
(define (exact-statistics xs [weights (map (lambda (_) 1) xs)])
  (define exact (map inexact->exact xs))
  (define shares
    (let* ([exact-weights (map inexact->exact weights)]
           [total (apply + exact-weights)])
      (map (lambda (weight) (/ weight total)) exact-weights)))
  (define mean (apply + (map * shares exact)))
  (values mean (apply + (map (lambda (share x) (* share (sqr (- x mean)))) shares exact))))

(define (exact-variance xs)
  (define-values (_ variance) (exact-statistics xs))
  variance)
