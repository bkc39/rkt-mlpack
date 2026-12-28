#lang racket/base

(require (only-in mlpack/core
                  flvector->host-matrix
                  flvector->host-vector
                  host-matrix->flvector
                  host-matrix-cols
                  host-matrix-rows
                  host-vector->flvector
                  list->host-vector)
         (only-in mlpack/core/private/array host-vector->float64)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters absent)
         (only-in mlpack/core/private/labels encode-labels labels-classes labels-codes labels-vector?)
         (only-in mlpack/core/private/scalars
                  all-finite?
                  check-finite-matrix
                  check-length
                  check-matrix
                  check-nonnegative
                  check-width
                  shown)
         (only-in mlpack/naive-bayes
                  gaussian-nb-params
                  gaussian-nb-result-n-features-in
                  gaussian-nb-result?)
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb checks)
                  check-priors
                  check-varied
                  finite?)
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model) gaussian-nb-result)
         (only-in racket/flonum
                  fl*
                  fl+
                  fl-
                  fl/
                  fl<
                  fl<=
                  fl=
                  flmax
                  flvector-length
                  flvector-ref
                  flvector-set!
                  for*/flvector
                  for/flvector
                  in-flvector
                  make-flvector)
         (only-in racket/list remove-duplicates)
         (only-in racket/match match match-define))

(provide gaussian-nb-partial-fit)

;; The means, their low parts and the variances hold a row for each class. A mean is the
;; exact sum of its two parts, and the first is that sum rounded.
(struct statistics (counts means lows variances))

(define (blank-statistics classes cols)
  (statistics (make-flvector classes 0.0)
              (make-flvector (* classes cols) 0.0)
              (make-flvector (* classes cols) 0.0)
              (make-flvector (* classes cols) 0.0)))

(struct earlier (classes statistics var-smoothing priors by-vector?))

(define (earlier-rows result cols)
  (match result
    [#f
     (match-define (hash* ['var-smoothing var-smoothing] ['priors priors]) (gaussian-nb-params))
     (earlier '() (blank-statistics 0 cols) var-smoothing priors #t)]
    [(gaussian-nb-result labels class-count theta theta-low raw-var _ var-smoothing priors)
     (earlier (labels-classes labels)
              (statistics (host-vector->flvector class-count)
                          (host-matrix->flvector theta)
                          (host-matrix->flvector theta-low)
                          (host-matrix->flvector raw-var))
              var-smoothing
              priors
              (labels-vector? labels))]))

(define (kind-of classes)
  (match classes
    [(cons (? exact-integer?) _) "exact integers"]
    [(cons (? string?) _) "strings"]
    [(cons (? symbol?) _) "symbols"]
    ['() #f]))

(define (check-kind who before batch y)
  (define expected (kind-of (earlier-classes before)))
  (when (and expected (not (equal? (kind-of batch) expected)))
    (raise-mlpack who "y: expected ~a, as the classes of result are, got ~e" expected y)))

(define (all-finite-in? xs)
  (for/and ([x (in-flvector xs)])
    (finite? x)))

(define (largest xs)
  (for/fold ([most 0.0]) ([x (in-flvector xs)])
    (flmax most x)))

(define (weights-of who sample-weight rows)
  (define (refuse-where weights wrong? expected)
    (for ([weight (in-flvector weights)]
          [row (in-naturals)]
          #:when (wrong? weight))
      (raise-mlpack who "sample-weight: expected ~a, got ~a at row ~a" expected weight row)))
  (cond
    [sample-weight
     (check-length who 'sample-weight sample-weight rows)
     (define weights (host-vector->flvector (host-vector->float64 sample-weight)))
     (refuse-where weights (lambda (weight) (not (finite? weight))) "finite values")
     (refuse-where weights (lambda (weight) (fl< weight 0.0)) "values of at least 0")
     weights]
    [else (make-flvector rows 1.0)]))

(define (heaviest-rows codes weights classes)
  (define rows (make-vector classes #f))
  (for ([code (in-vector codes)]
        [weight (in-flvector weights)]
        [row (in-naturals)])
    (define heaviest (vector-ref rows code))
    (define most
      (if heaviest
          (flvector-ref weights heaviest)
          0.0))
    (when (fl< most weight)
      (vector-set! rows code row)))
  rows)

(define (relative-weights codes weights heaviest)
  (for/flvector #:length (flvector-length weights)
                ([code (in-vector codes)] [weight (in-flvector weights)])
                (define row (vector-ref heaviest code))
                (if row
                    (fl/ weight (flvector-ref weights row))
                    0.0)))

(define (class-sums codes weights classes)
  (define sums (make-flvector classes 0.0))
  (for ([code (in-vector codes)]
        [weight (in-flvector weights)])
    (flvector-set! sums code (fl+ (flvector-ref sums code) weight)))
  sums)

(define (rows-at x cols rows)
  (for*/flvector #:length (* (vector-length rows) cols)
                 ([row (in-vector rows)] [column (in-range cols)])
                 (if row
                     (flvector-ref x (+ (* row cols) column))
                     0.0)))

(define (moments-about centres x cols codes weights totals)
  (define cells (flvector-length centres))
  (define differences (make-flvector cells 0.0))
  (define squares (make-flvector cells 0.0))
  (for ([code (in-vector codes)]
        [weight (in-flvector weights)]
        [row (in-naturals)]
        #:when (fl< 0.0 weight))
    (define class-start (* code cols))
    (define row-start (* row cols))
    (for ([column (in-range cols)])
      (define cell (+ class-start column))
      (define difference (fl- (flvector-ref x (+ row-start column)) (flvector-ref centres cell)))
      (define weighted (fl* weight difference))
      (flvector-set! differences cell (fl+ (flvector-ref differences cell) weighted))
      (flvector-set! squares cell (fl+ (flvector-ref squares cell) (fl* weighted difference)))))
  (define (divided sums)
    (for*/flvector #:length cells
                   ([code (in-range (flvector-length totals))] [column (in-range cols)])
                   (fl/ (flvector-ref sums (+ (* code cols) column)) (flvector-ref totals code))))
  (values (divided differences) (divided squares)))

;; The rounded sum and what the rounding took from it.
(define (two-sum a b)
  (define sum (fl+ a b))
  (define b-part (fl- sum a))
  (values sum (fl+ (fl- a (fl- sum b-part)) (fl- b b-part))))

(define (two-sums xs ys)
  (define n (flvector-length xs))
  (define sums (make-flvector n))
  (define lows (make-flvector n))
  (for ([x (in-flvector xs)]
        [y (in-flvector ys)]
        [i (in-naturals)])
    (define-values (sum low) (two-sum x y))
    (flvector-set! sums i sum)
    (flvector-set! lows i low))
  (values sums lows))

(define (elementwise combine xs ys)
  (for/flvector #:length (flvector-length xs)
                ([x (in-flvector xs)] [y (in-flvector ys)])
                (combine x y)))

;; Centring on a row leaves a constant column exact; on the heaviest, a light row far away
;; takes no digits from the others.
(define (batch-statistics X codes weights classes)
  (define cols (host-matrix-cols X))
  (define x (host-matrix->flvector X))
  (define heaviest (heaviest-rows codes weights classes))
  (define relative (relative-weights codes weights heaviest))
  (define totals (class-sums codes relative classes))
  (define (moments centres)
    (moments-about centres x cols codes relative totals))
  (define start (rows-at x cols heaviest))
  (define-values (shifts _) (moments start))
  (define nearly (elementwise fl+ start shifts))
  (define-values (corrections squares) (moments nearly))
  (define-values (means lows) (two-sums nearly corrections))
  (statistics (class-sums codes weights classes)
              means
              lows
              (elementwise (lambda (square correction) (fl- square (fl* correction correction)))
                           squares
                           corrections)))

;; The lighter side's step is at most the deviation of all the rows, and so its rounding is
;; small beside that, however far the light rows are.
(define (moved mean low variance light-variance apart light-share heavy-share)
  (define step (fl* light-share apart))
  (define-values (new-mean new-low) (two-sum mean (fl+ low step)))
  (values new-mean
          new-low
          (fl+ variance
               (fl+ (fl* light-share (fl- light-variance variance))
                    (fl* step (fl* heavy-share apart))))))

;; Of equal weights the higher mean moves, which gives both orders the same bits.
(define (add-class! into class from from-class cols)
  (match-define (statistics counts means lows variances) into)
  (match-define (statistics from-counts from-means from-lows from-variances) from)
  (define n-a (flvector-ref counts class))
  (define n-b (flvector-ref from-counts from-class))
  (define n (fl+ n-a n-b))
  (define share-a (fl/ n-a n))
  (define share-b (fl/ n-b n))
  (flvector-set! counts class n)
  (for ([column (in-range cols)])
    (define cell (+ (* class cols) column))
    (define from-cell (+ (* from-class cols) column))
    (define mean-a (flvector-ref means cell))
    (define mean-b (flvector-ref from-means from-cell))
    (define low-a (flvector-ref lows cell))
    (define low-b (flvector-ref from-lows from-cell))
    (define variance-a (flvector-ref variances cell))
    (define variance-b (flvector-ref from-variances from-cell))
    (define apart (fl+ (fl- mean-b mean-a) (fl- low-b low-a)))
    (define-values (mean low variance)
      (if (or (fl< n-b n-a) (and (fl= n-a n-b) (fl<= 0.0 apart)))
          (moved mean-a low-a variance-a variance-b apart share-b share-a)
          (moved mean-b low-b variance-b variance-a (fl- 0.0 apart) share-a share-b)))
    (flvector-set! means cell mean)
    (flvector-set! lows cell low)
    (flvector-set! variances cell variance)))

(define (add-classes! into classes from from-classes cols)
  (define places
    (for/hash ([class (in-list classes)]
               [place (in-naturals)])
      (values class place)))
  (for ([class (in-list from-classes)]
        [code (in-naturals)]
        #:when (fl< 0.0 (flvector-ref (statistics-counts from) code)))
    (add-class! into (hash-ref places class) from code cols)))

(define (largest-variance all cols)
  (define together (blank-statistics 1 cols))
  (for ([class (in-range (flvector-length (statistics-counts all)))])
    (add-class! together 0 all class cols))
  (largest (statistics-variances together)))

(define (classes->labels who classes by-vector?)
  (encode-labels who
                 (if by-vector?
                     (list->host-vector classes #:dtype 'int64)
                     classes)
                 (length classes)))

(define (resolved-priors who priors before classes)
  (match-define (earlier known _ _ kept _) before)
  (define (new-class)
    (define held
      (for/hash ([class (in-list known)])
        (values class #t)))
    (for/first ([class (in-list classes)]
                #:unless (hash-ref held class #f))
      class))
  (cond
    [(not (eq? priors absent)) (and priors (check-priors who priors (length classes)))]
    [(and kept (< (length known) (length classes)))
     (raise-mlpack who
                   "priors: result has them for ~a classes, and ~a is new: give one for each class"
                   (length known)
                   (shown (new-class)))]
    [else kept]))

(define (check-spread who all most epsilon)
  (match-define (statistics _ means _ variances) all)
  (unless (and (all-finite-in? means) (all-finite-in? variances) (finite? most))
    (raise-mlpack who "X: the values are too large for their squares"))
  (unless (finite? (fl+ epsilon (largest variances)))
    (raise-mlpack who "var-smoothing: the value is too large for the variances of X")))

(define (merged-fit who before batch-labels X weights priors var-smoothing)
  (match-define (earlier known rows-before kept-smoothing _ vectors-before?) before)
  (define cols (host-matrix-cols X))
  (define batch-classes (labels-classes batch-labels))
  (define batch (batch-statistics X (labels-codes batch-labels) weights (length batch-classes)))
  (define counted
    (for/list ([class (in-list batch-classes)]
               [count (in-flvector (statistics-counts batch))]
               #:when (fl< 0.0 count))
      class))
  (define labels
    (classes->labels who
                     (remove-duplicates (append known counted))
                     (and (labels-vector? batch-labels) vectors-before?)))
  (define classes (labels-classes labels))
  (define all (blank-statistics (length classes) cols))
  (add-classes! all classes rows-before known cols)
  (add-classes! all classes batch batch-classes cols)
  (match-define (statistics counts means lows variances) all)
  (unless (finite? (for/sum ([count (in-flvector counts)]) count))
    (raise-mlpack who "sample-weight: the weights of all rows have no finite sum"))
  (define given (resolved-priors who priors before classes))
  (define smoothing
    (if (eq? var-smoothing absent)
        kept-smoothing
        (real->double-flonum var-smoothing)))
  (define most (largest-variance all cols))
  (define epsilon (fl* smoothing most))
  (check-spread who all most epsilon)
  (define raw-var (flvector->host-matrix variances (length classes) cols))
  (check-varied who classes raw-var epsilon)
  (gaussian-nb-result labels
                      (flvector->host-vector counts)
                      (flvector->host-matrix means (length classes) cols)
                      (flvector->host-matrix lows (length classes) cols)
                      raw-var
                      epsilon
                      smoothing
                      given))

(define/who (gaussian-nb-partial-fit who
                                     result
                                     X
                                     y
                                     #:sample-weight [sample-weight #f]
                                     #:priors [priors absent]
                                     #:var-smoothing [var-smoothing absent])
  (unless (or (not result) (gaussian-nb-result? result))
    (raise-mlpack who "result: expected a gaussian-nb-result or #f, got ~e" result))
  (if result
      (check-width who 'X X (gaussian-nb-result-n-features-in result))
      (check-matrix who 'X X))
  (define before (earlier-rows result (host-matrix-cols X)))
  (define labels (encode-labels who y (host-matrix-rows X)))
  (check-kind who before (labels-classes labels) y)
  (define weights (weights-of who sample-weight (host-matrix-rows X)))
  (unless (eq? var-smoothing absent)
    (check-nonnegative who 'var-smoothing var-smoothing))
  (unless (all-finite? X)
    (check-finite-matrix who 'X X))
  (define weighed? (fl< 0.0 (largest weights)))
  (define given-again? (not (and (eq? priors absent) (eq? var-smoothing absent))))
  (cond
    [(or weighed? (and result given-again?))
     (merged-fit who before labels X weights priors var-smoothing)]
    [result]
    [else (raise-mlpack who "sample-weight: expected a weight of more than 0")]))
