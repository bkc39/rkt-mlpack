#lang racket/base

(require mlpack
         (only-in mlpack/core/private/array blank-matrix)
         mlpack/extras
         (only-in racket/list append* make-list range take)
         (only-in racket/match match match-define)
         rackunit
         (only-in "private/laws.rkt"
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  floats
                  huge
                  huge-shown)
         (only-in "private/model-laws.rkt" bars)
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/nb-batches.rkt"
                  check-same-fit
                  column
                  fields
                  fields-of
                  fit-batches
                  fit-rows)
         (only-in "private/twin.rkt" check-relative))

(define four (column 0 1 3 4))
(define ab '(a a b b))

(define (first-fit)
  (gaussian-nb-partial-fit #f four ab))

(define (refusal text)
  (string-append "gaussian-nb-partial-fit: " text))

(define (check-refused-first-and-later . cases)
  (check-all-refusals (for*/list ([result (in-list (list #f (first-fit)))]
                                  [case (in-list cases)])
                        (match-define (cons text call) case)
                        (cons (refusal text) (lambda () (call result))))))

(define ((batch X y) result)
  (gaussian-nb-partial-fit result X y))

(define ((weighing . weights) result)
  (gaussian-nb-partial-fit result four ab #:sample-weight (apply floats weights)))

(define ((with-priors priors) result)
  (gaussian-nb-partial-fit result four ab #:priors priors))

(define ((smoothing by) result)
  (gaussian-nb-partial-fit result four ab #:var-smoothing by))

(define (y-refusal shown)
  (string-append "y: expected an int64 host-vector, or a list of exact integers, strings or symbols, "
                 "got "
                 shown))

(test-case "what is no batch is refused, first or later"
  (check-refused-first-and-later
   (cons "X: expected a host-matrix, got 5" (batch 5 ab))
   (cons "X: expected a float64 matrix, got int64" (batch (blank-matrix 4 1 'int64) ab))
   (cons (y-refusal "'(1.0 2.0 3.0 4.0)") (batch four '(1.0 2.0 3.0 4.0)))
   (cons (y-refusal "'(a \"a\" b b)") (batch four '(a "a" b b)))
   (cons (y-refusal "'()") (batch four '()))
   (cons "y: expected 4 elements, got 3" (batch four '(a a b)))
   (cons "sample-weight: expected a host-vector, got '(1 1 1 1)"
         (lambda (result) (gaussian-nb-partial-fit result four ab #:sample-weight '(1 1 1 1))))
   (cons "sample-weight: expected 4 elements, got 3" (weighing 1.0 1.0 1.0))
   (cons "sample-weight: expected finite values, got +nan.0 at row 1"
         (weighing 1.0 +nan.0 +inf.0 1.0))
   (cons "sample-weight: expected finite values, got -inf.0 at row 2" (weighing 1.0 -1.0 -inf.0 1.0))
   (cons "sample-weight: expected values of at least 0, got -0.5 at row 2"
         (weighing 1.0 1.0 -0.5 -1.0))
   (cons "var-smoothing: expected a finite real of at least 0, got -1e-9" (smoothing -1e-9))
   (cons "var-smoothing: expected a finite real of at least 0, got +inf.0" (smoothing +inf.0))
   (cons "var-smoothing: expected a finite real of at least 0, got +nan.0" (smoothing +nan.0))
   (cons "var-smoothing: expected a finite real of at least 0, got #f" (smoothing #f))))

(define (too-varied-for by)
  (lambda (result) (gaussian-nb-partial-fit result (column 0 20 0 20) ab #:var-smoothing by)))

(define ((after-weights counts) _)
  (gaussian-nb-partial-fit (gaussian-nb-partial-fit #f four ab #:sample-weight (apply floats counts))
                           four
                           ab
                           #:sample-weight (floats 1e308 1.0 1.0 1.0)))

(test-case "values that no fit of the rows so far can take are refused, first or later"
  (define wide (list*->host-matrix '((0 1) (1 5) (3 +nan.0) (-inf.0 4))))
  (define wide-fit (gaussian-nb-fit (list*->host-matrix '((0 1) (1 5) (3 2) (7 4))) ab))
  (define (on-wide result weights)
    (gaussian-nb-partial-fit (and result wide-fit) wide ab #:sample-weight weights))
  (define squares "X: the values are too large for their squares")
  (define smoothed "var-smoothing: the value is too large for the variances of X")
  (check-refused-first-and-later
   (cons "X: expected finite values, got +nan.0 at row 2, column 1"
         (lambda (result) (on-wide result #f)))
   (cons "X: expected finite values, got +nan.0 at row 2, column 1"
         (lambda (result) (on-wide result (floats 1.0 1.0 0.0 1.0))))
   (cons "sample-weight: the weights of all rows have no finite sum" (weighing 1e308 1e308 1.0 1.0))
   (cons "sample-weight: the weights of all rows have no finite sum" (weighing 1e308 1.0 1e308 1.0))
   (cons "sample-weight: the weights of all rows have no finite sum"
         (after-weights '(5e307 5e307 1.0 1.0)))
   (cons "sample-weight: the weights of all rows have no finite sum"
         (after-weights '(1.0 1.0 5e307 5e307)))
   (cons "priors: expected a host-vector, got '(0.5 0.5)" (with-priors '(0.5 0.5)))
   (cons "priors: expected 2 elements, got 3" (with-priors (floats 0.25 0.25 0.5)))
   (cons "priors: expected finite values, got +nan.0 at element 1" (with-priors (floats 1.0 +nan.0)))
   (cons "priors: expected values of at least 0, got -0.5 at element 1"
         (with-priors (floats 1.5 -0.5)))
   (cons "priors: expected a sum of 1, got 1.5" (with-priors (floats 1.0 0.5)))
   (cons squares (batch (column 0 1e200 3 4) ab))
   (cons squares (batch (column -1.7e308 1.7e308 3 4) ab))
   (cons squares (batch (column 0 1 1e200 1e200) ab))
   (cons smoothed (too-varied-for 1e308))
   (cons smoothed
         (lambda (_) (gaussian-nb-partial-fit #f (column -9e153 9e153) '(a a) #:var-smoothing 1.5)))))

(test-case "a first batch without a weight above 0 is refused"
  (check-refusals [(refusal "sample-weight: expected a weight of more than 0")
                   (gaussian-nb-partial-fit #f four ab #:sample-weight (floats 0.0 0.0 0.0 0.0))]))

(define (variance-refusal place class)
  (refusal
   (format "X: column ~a has too little variance in class ~a, even with var-smoothing" place class)))

(define (without-smoothing result rows y)
  (gaussian-nb-partial-fit result (list*->host-matrix rows) y #:var-smoothing 0))

(test-case "a variance of the answer that is 0 or too small to divide by is refused, not one of the batch"
  (define rows '((0 1) (1 2) (0 5) (1 6)))
  (define start (without-smoothing #f rows '(1 1 3 3)))
  (check-refusals [(variance-refusal 0 "'calm") (gaussian-nb-partial-fit #f (column 1) '(calm))]
                  [(variance-refusal 1 "3")
                   (without-smoothing #f '((0 1) (1 2) (0 5) (1 5) (2 5)) '(1 1 3 3 3))]
                  [(variance-refusal 0 "'a") (without-smoothing #f '((0) (1e-155)) '(a a))]
                  [(variance-refusal 0 "2") (without-smoothing start '((9 9)) '(2))]
                  [(variance-refusal 0 (format "a string of ~a characters" (string-length bars)))
                   (without-smoothing #f '((0) (1) (5)) (list "a" "a" bars))])
  (check-same-fit
   (without-smoothing start '((5 5)) '(3))
   (gaussian-nb-fit (list*->host-matrix (append rows '((5 5)))) '(1 1 3 3 3) #:var-smoothing 0)))

(test-case "a batch that does not match the fit is refused"
  (define integers (gaussian-nb-fit four (list->host-vector '(0 0 1 1))))
  (define strings (gaussian-nb-fit four '("a" "a" "b" "b")))
  (define weighed (gaussian-nb-fit four ab #:priors (floats 0.5 0.5)))
  (check-refusals
   [(refusal "result: expected a gaussian-nb-result or #f, got 'fit")
    (gaussian-nb-partial-fit 'fit four ab)]
   [(refusal "X: expected 1 columns, got 2")
    (gaussian-nb-partial-fit (first-fit) (list*->host-matrix '((1 2))) '(a))]
   [(refusal "y: expected symbols, as the classes of result are, got '(1 2)")
    (gaussian-nb-partial-fit (first-fit) (column 1 2) '(1 2))]
   [(refusal "y: expected exact integers, as the classes of result are, got '(a)")
    (gaussian-nb-partial-fit integers (column 1) '(a))]
   [(refusal "y: expected strings, as the classes of result are, got '(a)")
    (gaussian-nb-partial-fit strings (column 1) '(a) #:sample-weight (floats 0.0))]
   [(refusal "priors: result has them for 2 classes, and 'c is new: give one for each class")
    (gaussian-nb-partial-fit weighed (column 1 2 3) '(d a c))]
   [(refusal (format "priors: result has them for 2 classes, and a symbol of ~a characters is new: ~a"
                     (string-length bars)
                     "give one for each class"))
    (gaussian-nb-partial-fit weighed (column 1) (list (string->symbol bars)))]
   [(refusal "priors: expected 3 elements, got 2")
    (gaussian-nb-partial-fit weighed (column 1) '(c) #:priors (floats 0.5 0.5))]))

(test-case "a refused batch leaves the fit as it was"
  (define start (first-fit))
  (define (next)
    (fields-of (gaussian-nb-partial-fit start (column 5 6) '(b c))))
  (define want (next))
  (for ([call (in-list (list (batch (column 1 1e200) '(a b))
                             (batch (column 1 +nan.0) '(a b))
                             (batch (column 1 2) '(0 1))
                             (weighing 1.0 1.0 1.0 +inf.0)))])
    (check-exn exn:fail:mlpack? (lambda () (call start)))
    (check-equal? (next) want)))

(test-case "a refusal costs under 1 MB, however long its value would print"
  (define start (first-fit))
  (check-cheap-refusals
   [(refusal (string-append "result: expected a gaussian-nb-result or #f, got " huge-shown))
    (gaussian-nb-partial-fit huge four ab)]
   [(refusal (string-append "X: expected a host-matrix, got " huge-shown))
    (gaussian-nb-partial-fit start huge ab)]
   [(refusal (y-refusal huge-shown)) (gaussian-nb-partial-fit start four huge)]
   [(refusal (string-append "sample-weight: expected a host-vector, got " huge-shown))
    (gaussian-nb-partial-fit start four ab #:sample-weight huge)]
   [(refusal (string-append "priors: expected a host-vector, got " huge-shown))
    (gaussian-nb-partial-fit start four ab #:priors huge)]
   [(refusal (string-append "var-smoothing: expected a finite real of at least 0, got " huge-shown))
    (gaussian-nb-partial-fit start four ab #:var-smoothing huge)]))

(define (least-processor-time thunk)
  (define (once)
    (define start (current-process-milliseconds (current-thread)))
    (thunk)
    (- (current-process-milliseconds (current-thread)) start))
  (collect-garbage)
  (min (once) (once) (once)))

(test-case "refusing a new class takes about the time of a batch, at 20,000 classes"
  (define n 20000)
  (define priors (list->host-vector (make-list n (/ 1.0 n))))
  (define fitted (gaussian-nb-partial-fit #f (apply column (range n)) (range n) #:priors priors))
  (define accepted (least-processor-time (lambda () ((batch (column 1) '(0)) fitted))))
  (define refused
    (least-processor-time
     (lambda () (check-exn #rx"and 20000 is new" (lambda () ((batch (column 1) (list n)) fitted))))))
  (check < refused (* 10 (max 1 accepted))))

(define (check-worked fitted counts means variances)
  (match-define (fields _ got-counts got-means _ got-variances _ _ _) (fields-of fitted))
  (check-relative got-counts counts 1e-15)
  (check-relative got-means means 1e-15)
  (check-relative got-variances variances 1e-15))

(define six '((0) (1) (2) (5) (7) (9)))
(define aabb '(a a a b b b))

(test-case "values near the largest whose squares fit merge as in one fit, and the library takes the answer"
  (for ([scale (in-list '(1e150 1e153))])
    (define rows (map (lambda (row) (map (lambda (x) (* scale x)) row)) six))
    (define fitted (fit-batches rows aabb '(4 6)))
    (define X (list*->host-matrix rows))
    (check-same-fit fitted (fit-rows rows aabb))
    (check-equal? (gaussian-nb-predict fitted X) aabb)
    (check-true (host-matrix? (gaussian-nb-predict-proba fitted X)))
    (check-equal? (fields-of (bytes->model (model->bytes fitted))) (fields-of fitted))
    (check-true (gaussian-nb-result? (gaussian-nb-partial-fit fitted X aabb)))))

(test-case "rows far apart keep their statistics however large or small their weight"
  (define rows '((1e10 0.1) (3e10 0.2) (8e10 0.7)))
  (define (spread weight)
    (match-define (fields _ _ theta theta-low raw-var epsilon _ _)
      (fields-of (fit-batches rows '(a a a) '(3) #:weights (list weight weight weight))))
    (list theta theta-low raw-var epsilon))
  (for ([weight (in-list '(1e-320 1e-300 1e300))])
    (check-equal? (spread weight) (spread 1.0))))

(test-case "a class of tiny weights beside one of huge weights keeps its statistics"
  (define two-scales '(1e300 1e300 1e300 1e-100 1e-100 1e-100))
  (define (check-both rows y weights ends)
    (define fitted (fit-batches rows y ends #:weights weights))
    (check-worked fitted '(3e300 3e-100) '((1.0) (7.0)) (list (list (/ 2.0 3.0)) (list (/ 8.0 3.0))))
    (check-equal? (gaussian-nb-predict fitted (column 1 7)) '(a a)))
  (check-both six aabb two-scales '(6))
  (check-both six aabb two-scales '(3 6))
  (check-both six aabb two-scales '(4 6))
  (check-both (reverse six) (reverse aabb) (reverse two-scales) '(3 6)))

(define (pick xs)
  (list-ref xs (random (length xs))))

(define stream-scales '(1.0 1.0 1e150 1e153 1e155 1e-150 1e-155 1e-160 0.0))
(define stream-weights '(0.0 1.0 1e-300 1e300 1e-320 0.3 1e-100))

(define sentences
  '(#rx"^X: the values are too large for their squares$"
    #rx"^X: column [0-9]+ has too little variance in class '[abc], even with var-smoothing$"
    #rx"^sample-weight: expected a weight of more than 0$"))

(define (random-batch cols weighted?)
  (define rows (add1 (random 5)))
  (define scale (pick stream-scales))
  (values (for/list ([_ (in-range rows)])
            (for/list ([_ (in-range cols)])
              (* scale (- (random) 0.5))))
          (for/list ([_ (in-range rows)])
            (pick '(a b c)))
          (and weighted?
               (for/list ([_ (in-range rows)])
                 (pick stream-weights)))))

;; A row at the mean of a class whose prior has rounded to 0 may be too far from every other.
(define (answer-problem fitted)
  (define priors (->data (gaussian-nb-result-class-prior fitted)))
  (define asked
    (list*->host-matrix (for/list ([means (in-list (->data (gaussian-nb-result-theta fitted)))]
                                   [prior (in-list priors)]
                                   #:when (positive? prior))
                          means)))
  (define saved (model->bytes fitted))
  (cond
    [(not (= (length (gaussian-nb-predict fitted asked)) (host-matrix-rows asked))) "labels"]
    [(not (for*/and ([row (in-list (->data (gaussian-nb-predict-proba fitted asked)))]
                     [p (in-list row)])
            (<= 0.0 p 1.0)))
     "probabilities"]
    [(not (equal? (model->bytes (bytes->model saved)) saved)) "bytes"]
    [else #f]))

(define (text-after who message)
  (match (regexp-match (regexp (string-append "^" who ": (.*)$")) message)
    [(list _ text) text]
    [_ (string-append "not of " who ": " message)]))

(define (answer-or-refusal who thunk)
  (with-handlers ([exn:fail? (lambda (e) (text-after who (exn-message e)))])
    (thunk)))

(define (wrong-refusal text rows y weighted?)
  (define one-fit
    (if weighted?
        text
        (answer-or-refusal "gaussian-nb-fit" (lambda () (fit-rows rows y)))))
  (if (and (equal? text one-fit) (ormap (lambda (sentence) (regexp-match? sentence text)) sentences))
      '()
      (list (list text one-fit rows y))))

(define (wrong-in-stream)
  (define cols (add1 (random 3)))
  (define weighted? (zero? (random 2)))
  (for/fold ([result #f]
             [rows '()]
             [y '()]
             [wrong '()]
             #:result wrong)
            ([_ (in-range (add1 (random 4)))])
    (define-values (new-rows new-y new-weights) (random-batch cols weighted?))
    (define all-rows (append rows new-rows))
    (define all-y (append y new-y))
    (define answer
      (answer-or-refusal "gaussian-nb-partial-fit"
                         (lambda ()
                           (gaussian-nb-partial-fit result
                                                    (list*->host-matrix new-rows)
                                                    new-y
                                                    #:sample-weight
                                                    (and new-weights (apply floats new-weights))))))
    (cond
      [(string? answer)
       (values result rows y (append (wrong-refusal answer all-rows all-y weighted?) wrong))]
      [else
       (define problem (answer-problem answer))
       (values answer
               all-rows
               all-y
               (if problem
                   (cons problem wrong)
                   wrong))])))

(test-case "in 2,000 random streams the library takes every answer, and every refusal is one fit's"
  (define wrong
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed 11)
      (append* (for/list ([_ (in-range 2000)])
                 (wrong-in-stream)))))
  (check-equal? (take wrong (min 3 (length wrong))) '()))
