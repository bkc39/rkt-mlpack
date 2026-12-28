#lang racket/base

(require mlpack
         (only-in mlpack/core/private/hyperparameters absent)
         (only-in mlpack/core/private/labels labels-classes)
         mlpack/extras
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model)
                  [gaussian-nb-result assembled])
         (only-in racket/list drop last take)
         (only-in racket/match match match-define)
         (only-in racket/math sqr)
         rackunit
         (only-in "model-probes.rkt" ->data)
         (only-in "twin.rkt" check-relative))

(provide batch-fits
         check-same-fit
         column
         exact-statistics
         exact-variance
         (struct-out fields)
         fields-of
         fit-batches
         fit-rows)

(struct fields (classes counts theta theta-low raw-var epsilon var-smoothing priors) #:transparent)

(define (fields-of m)
  (match m
    [(assembled labels class-count theta theta-low raw-var epsilon var-smoothing priors)
     (apply fields
            (labels-classes labels)
            (map ->data (list class-count theta theta-low raw-var epsilon var-smoothing priors)))]))

(define (column . values)
  (list*->host-matrix (map list values)))

(define (fit-rows rows y)
  (gaussian-nb-fit (list*->host-matrix rows) y))

;; ends counts the rows up to the end of each batch.
(define (batch-fits rows
                    y
                    ends
                    #:weights [weights #f]
                    #:after [start #f]
                    #:var-smoothing [var-smoothing absent])
  (for/fold ([fits '()]
             #:result (reverse fits))
            ([from (in-list (cons 0 ends))]
             [to (in-list ends)])
    (define (cut xs)
      (take (drop xs from) (- to from)))
    (define previous
      (match fits
        ['() start]
        [(cons fit _) fit]))
    (cons (gaussian-nb-partial-fit previous
                                   (list*->host-matrix (cut rows))
                                   (cut y)
                                   #:sample-weight (and weights (list->host-vector (cut weights)))
                                   #:var-smoothing var-smoothing)
          fits)))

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
  (match-define (fields _ _ theta _ raw-var _ _ _) (fields-of want))
  (+ 1e-13 (* 1e-15 (largest-ratio theta raw-var))))

(define (check-same-fit got want #:tolerance [tolerance (tolerance-for want)])
  (match-define (fields classes counts theta _ raw-var epsilon _ _) (fields-of got))
  (match-define (fields want-classes want-counts want-theta _ want-raw-var want-epsilon _ _)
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

(define (exact-statistics xs [weights (map (lambda (_) 1) xs)])
  (define exact (map inexact->exact xs))
  (define exact-weights (map inexact->exact weights))
  (define total (apply + exact-weights))
  (define shares (map (lambda (weight) (/ weight total)) exact-weights))
  (define mean (apply + (map * shares exact)))
  (values mean (apply + (map (lambda (share x) (* share (sqr (- x mean)))) shares exact))))

(define (exact-variance xs)
  (define-values (_ variance) (exact-statistics xs))
  variance)
