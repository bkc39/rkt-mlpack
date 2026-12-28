#lang racket/base

(require mlpack
         (only-in mlpack/core/private/hyperparameters absent)
         (only-in mlpack/core/private/labels labels-classes)
         mlpack/extras
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model)
                  [gaussian-nb-result assembled])
         (only-in racket/list first last remove-duplicates split-at)
         (only-in racket/match match match-define)
         (only-in racket/math sqr)
         rackunit
         (only-in "laws.rkt" noise)
         (only-in "model-probes.rkt" ->data)
         (only-in "twin.rkt" check-relative))

(provide batch-fits
         check-exact
         check-same-fit
         column
         exact-statistics
         exact-variance
         (struct-out fields)
         fields-of
         fit-batches
         fit-rows
         noise-rows
         random-ends
         random-weights
         seeded)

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
  (define weighted? (and weights #t))
  (for/fold ([fits '()]
             [rows rows]
             [y y]
             [weights (or weights '())]
             #:result (reverse fits))
            ([from (in-list (cons 0 ends))]
             [to (in-list ends)])
    (define size (- to from))
    (define-values (batch-rows later-rows) (split-at rows size))
    (define-values (batch-y later-y) (split-at y size))
    (define-values (batch-weights later-weights) (split-at weights (if weighted? size 0)))
    (define previous
      (match fits
        ['() start]
        [(cons fit _) fit]))
    (define fitted
      (gaussian-nb-partial-fit previous
                               (list*->host-matrix batch-rows)
                               batch-y
                               #:sample-weight (and weighted? (list->host-vector batch-weights))
                               #:var-smoothing var-smoothing))
    (values (cons fitted fits) later-rows later-y later-weights)))

(define (fit-batches rows y ends #:weights [weights #f] #:after [start #f])
  (last (batch-fits rows y ends #:weights weights #:after start)))

(define (largest-ratio theta raw-var)
  (for*/fold ([largest 0.0])
             ([(means variances) (in-parallel (in-list theta) (in-list raw-var))]
              [(mean variance) (in-parallel (in-list means) (in-list variances))]
              #:when (positive? variance))
    (max largest (/ (abs mean) (sqrt variance)))))

;; A fit in one call rounds its means, which costs a variance that builds on them digits in
;; proportion to the mean over the deviation.
(define (tolerance-for want)
  (match-define (fields _ _ theta _ raw-var _ _ _) (fields-of want))
  (+ 1e-13 (* 5e-17 (largest-ratio theta raw-var))))

(define (check-same-fit got want)
  (define tolerance (tolerance-for want))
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
  (define mean (/ (apply + (map * exact-weights exact)) total))
  (define square (/ (apply + (map (lambda (weight x) (* weight x x)) exact-weights exact)) total))
  (values mean (- square (sqr mean))))

(define (exact-variance xs)
  (define-values (_ variance) (exact-statistics xs))
  variance)

;; A mean is the sum of its two parts, and its error is in deviations. The variance's is a
;; share of the exact one.
(define (check-exact fitted rows y #:weights [weights #f] #:tolerance [tolerance 1e-13])
  (match-define (fields classes _ theta theta-low raw-var _ _ _) (fields-of fitted))
  (for* ([(class code) (in-parallel classes (in-naturals))]
         [column (in-range (length (first rows)))])
    (define (cell matrix)
      (inexact->exact (list-ref (list-ref matrix code) column)))
    (define (of-class values)
      (for/list ([value (in-list values)]
                 [label (in-list y)]
                 #:when (equal? label class))
        value))
    (define xs (of-class (map (lambda (row) (list-ref row column)) rows)))
    (define-values (mean variance)
      (if weights
          (exact-statistics xs (of-class weights))
          (exact-statistics xs)))
    (define mean-error (- (+ (cell theta) (cell theta-low)) mean))
    (with-check-info (['class class] ['column column])
                     (check-within (map real->double-flonum
                                        (list (/ mean-error (sqrt (real->double-flonum variance)))
                                              (/ (- (cell raw-var) variance) variance)))
                                   '(0.0 0.0)
                                   tolerance))))

(define (seeded seed draw)
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed seed)
    (draw)))

(define (noise-rows rows cols #:seed [seed 1] #:offset [offset 0.0])
  (for/list ([row (in-list (host-matrix->list* (noise rows cols #:seed seed)))])
    (map (lambda (x) (+ offset x)) row)))

(define (random-weights n seed)
  (seeded seed
          (lambda ()
            (for/list ([_ (in-range n)])
              (+ 0.1 (random))))))

(define (random-ends rows seed)
  (define (draw)
    (for/list ([_ (in-range (add1 (random 40)))])
      (+ 2 (random (- rows 2)))))
  (append (sort (remove-duplicates (seeded seed draw)) <) (list rows)))
