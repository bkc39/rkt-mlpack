#lang racket/base

(require (only-in ffi/unsafe _double ptr-set!)
         mlpack
         (only-in mlpack/core/private/array blank-matrix host-matrix-memory)
         (only-in mlpack/core/private/labels encode-labels)
         (only-in mlpack/naive-bayes/private/gaussian-nb
                  gaussian-nb-result-priors
                  gaussian-nb-result-raw-var
                  gaussian-nb-result-theta-low
                  gaussian-nb-result-var-smoothing)
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model)
                  [gaussian-nb-result assembled])
         (only-in racket/match match match-define)
         rackunit
         (only-in "private/laws.rkt"
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  cycle
                  noise)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s sealed setting two-classes)
         (only-in "private/model-laws.rkt" check-reloaded reloaded)
         (only-in "private/model-probes.rkt" ->data))

(define queries (noise 50 3 #:seed 5))

(define (shifted offset)
  (list*->host-matrix (for/list ([row (in-list (host-matrix->list* (noise 60 3 #:seed 4)))])
                        (map (lambda (x) (+ offset x)) row))))

(define (observed m)
  (append (map (lambda (part) (->data (part m)))
               (list gaussian-nb-result-classes
                     gaussian-nb-result-class-count
                     gaussian-nb-result-class-prior
                     gaussian-nb-result-theta
                     gaussian-nb-result-var
                     gaussian-nb-result-epsilon
                     gaussian-nb-result-n-features-in
                     gaussian-nb-result-raw-var
                     gaussian-nb-result-theta-low
                     gaussian-nb-result-var-smoothing
                     gaussian-nb-result-priors))
          (map (lambda (predict) (->data (predict m queries)))
               (list gaussian-nb-predict gaussian-nb-predict-proba))))

(test-case "a saved and loaded fit is the fitted one to the bit, and saves to the same bytes"
  (for* ([y (in-list (list (cycle 60 'a 'b 'c)
                           (cycle 60 "a" "b" "c")
                           (cycle 60 0 1 2)
                           (list->host-vector (cycle 60 0 1 2))))]
         [priors (in-list (list #f (list->host-vector '(0.2 0.7 0.1))))])
    (define fitted (gaussian-nb-fit (noise 60 3 #:seed 4) y #:priors priors #:var-smoothing 1e-3))
    (check-reloaded observed fitted)
    (check-equal? (model->bytes (reloaded fitted)) (model->bytes fitted))))

(test-case "a fit in one call has zeros in theta-low"
  (for ([offset (in-list '(0.0 1e6 1.7e9))])
    (define fitted (gaussian-nb-fit (shifted offset) (cycle 60 'a 'b 'c)))
    (check-equal? (->data (gaussian-nb-result-theta-low fitted))
                  '((0.0 0.0 0.0) (0.0 0.0 0.0) (0.0 0.0 0.0)))))

(define (items . overrides)
  (define (field key
                 default)
    (setting overrides key default))
  `((str "gaussian-nb-result") ,mlpack-u16s
                               ,@(field 'labels
                                        two-classes)
                               ,(field 'class-count
                                       '(f64s 2.0 3.0))
                               ,(field 'theta
                                       '(f64-matrix 2 1 1.0 7.0))
                               ,(field 'theta-low
                                       '(f64-matrix 2 1 0.0 0.0))
                               ,(field 'raw-var
                                       '(f64-matrix 2 1 1.0 2.5))
                               (f64 ,(field 'epsilon
                                            0.5))
                               (f64 ,(field 'var-smoothing
                                            0.0))
                               ,@(field 'priors
                                        '((u8 0)))))

(define (priors-items . priors)
  `((u8 1) (f64s ,@priors)))

(test-case "a fit made by hand loads, predicts and saves back to its bytes"
  (define b (sealed (items)))
  (define m (bytes->model b))
  (check-equal? (gaussian-nb-result-classes m) '(a b))
  (check-equal? (->data (gaussian-nb-result-var m)) '((1.5) (3.0)))
  (check-equal? (->data (gaussian-nb-result-class-prior m)) '(0.4 0.6))
  (check-equal? (gaussian-nb-predict m (list*->host-matrix '((0) (8)))) '(a b))
  (check-equal? (model->bytes m) b)
  (define weighed (bytes->model (sealed (items `(priors ,(priors-items 0.25 0.75))))))
  (check-equal? (->data (gaussian-nb-result-class-prior weighed)) '(0.25 0.75)))

(define too-large "theta-low: expected values too small to change theta when added to it")

(define forged
  `(("class-count: expected 2 elements, one for each class, got 1" (class-count (f64s 2.0)))
    ("class-count: expected 2 elements, one for each class, got 3" (class-count (f64s 2.0 3.0 1.0)))
    ("class-count: expected finite counts of more than 0" (class-count (f64s 2.0 0.0)))
    ("class-count: expected finite counts of more than 0" (class-count (f64s -1.0 3.0)))
    ("class-count: expected finite counts of more than 0" (class-count (f64s +nan.0 3.0)))
    ("class-count: expected finite counts of more than 0" (class-count (f64s 2.0 +inf.0)))
    ("class-count: expected finite counts of more than 0" (class-count (f64s 1.7e308 1.7e308)))
    ("theta: expected 2 rows, one for each class, got 1" (theta (f64-matrix 1 1 1.0)))
    ("theta: expected 2 rows, one for each class, got 3" (theta (f64-matrix 3 1 1.0 2.0 3.0)))
    ("theta: expected at least 1 column, got 0" (theta (f64-matrix 2 0))
                                                (theta-low (f64-matrix 2 0))
                                                (raw-var (f64-matrix 2 0)))
    ("theta: expected finite values" (theta (f64-matrix 2 1 1.0 +nan.0)))
    ("theta: expected finite values" (theta (f64-matrix 2 1 -inf.0 7.0)))
    ("theta-low: expected the shape of theta, 2 by 1, got 1 by 1" (theta-low (f64-matrix 1 1 0.0)))
    ("theta-low: expected the shape of theta, 2 by 1, got 2 by 2"
     (theta-low (f64-matrix 2 2 0.0 0.0 0.0 0.0)))
    ("theta-low: expected finite values" (theta-low (f64-matrix 2 1 0.0 +nan.0)))
    ("theta-low: expected finite values" (theta-low (f64-matrix 2 1 -inf.0 0.0)))
    (,too-large (theta-low (f64-matrix 2 1 0.0 1.0)))
    (,too-large (theta-low (f64-matrix 2 1 ,(expt 2.0 -52) 0.0)))
    ("raw-var: expected the shape of theta, 2 by 1, got 1 by 1" (raw-var (f64-matrix 1 1 1.0)))
    ("raw-var: expected the shape of theta, 2 by 1, got 2 by 2"
     (raw-var (f64-matrix 2 2 1.0 2.0 3.0 4.0)))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 1.0 -1.0)))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 +nan.0 1.0)))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 1.0 +inf.0)))
    ("epsilon: expected a finite real of at least 0" (epsilon -0.5))
    ("epsilon: expected a finite real of at least 0" (epsilon +nan.0))
    ("epsilon: expected a finite real of at least 0" (epsilon +inf.0))
    ("var-smoothing: expected a finite real of at least 0" (var-smoothing -0.5))
    ("var-smoothing: expected a finite real of at least 0" (var-smoothing +nan.0))
    ("var-smoothing: expected a finite real of at least 0" (var-smoothing +inf.0))
    ("raw-var: too little variance, even with epsilon" (raw-var (f64-matrix 2 1 1.0 0.0))
                                                       (epsilon 0.0))
    ("raw-var: too little variance, even with epsilon" (raw-var (f64-matrix 2 1 1.0 1e-310))
                                                       (epsilon 0.0))
    ("raw-var: a variance with epsilon is not finite" (raw-var (f64-matrix 2 1 1.0 1.7e308))
                                                      (epsilon 1.7e308))
    ("priors: expected 2 elements, got 1" (priors ,(priors-items 1.0)))
    ("priors: expected 2 elements, got 3" (priors ,(priors-items 0.5 0.25 0.25)))
    ("priors: expected finite values, got +nan.0 at element 1" (priors ,(priors-items 1.0 +nan.0)))
    ("priors: expected finite values, got +inf.0 at element 0" (priors ,(priors-items +inf.0 0.5)))
    ("priors: expected values of at least 0, got -0.5 at element 1" (priors ,(priors-items 1.5 -0.5)))
    ("priors: expected a sum of 1, got 1.5" (priors ,(priors-items 0.5 1.0)))))

(define (forged-refusals problems)
  (for/list ([problem (in-list problems)])
    (match-define (cons message overrides) problem)
    (cons (invalid "gaussian-nb-result" message)
          (lambda () (bytes->model (sealed (apply items overrides)))))))

(test-case "each forged problem is refused with its message on loading"
  (check-all-refusals (forged-refusals forged)))

(define twice-forged
  `(("class-count: expected 2 elements, one for each class, got 1" (class-count (f64s 0.0)))
    ("class-count: expected finite counts of more than 0" (class-count (f64s 2.0 0.0))
                                                          (theta (f64-matrix 1 1 1.0)))
    ("theta: expected 2 rows, one for each class, got 1" (theta (f64-matrix 1 0)))
    ("theta: expected at least 1 column, got 0" (theta (f64-matrix 2 0)))
    ("theta: expected finite values" (theta (f64-matrix 2 1 1.0 +nan.0))
                                     (theta-low (f64-matrix 1 1 0.0)))
    ("theta-low: expected the shape of theta, 2 by 1, got 1 by 1" (theta-low (f64-matrix 1 1 +nan.0)))
    ("theta-low: expected finite values" (theta-low (f64-matrix 2 1 1.0 +nan.0)))
    (,too-large (theta-low (f64-matrix 2 1 1.0 0.0)) (raw-var (f64-matrix 1 1 1.0)))
    ("raw-var: expected the shape of theta, 2 by 1, got 1 by 1" (raw-var (f64-matrix 1 1 -1.0)))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 1.0 -1.0))
                                                     (epsilon -0.5))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 0.0 -1.0))
                                                     (epsilon 0.0))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 -1.0 0.0))
                                                     (epsilon 0.0))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 1.7e308 +nan.0))
                                                     (epsilon 1.7e308))
    ("raw-var: expected finite values of at least 0" (raw-var (f64-matrix 2 1 +nan.0 1.7e308))
                                                     (epsilon 1.7e308))
    ("epsilon: expected a finite real of at least 0" (epsilon -0.5) (var-smoothing -0.5))
    ("epsilon: expected a finite real of at least 0" (epsilon -0.5)
                                                     (raw-var (f64-matrix 2 1 1.0 0.0)))
    ("epsilon: expected a finite real of at least 0" (epsilon +inf.0) (priors ,(priors-items 1.0)))
    ("var-smoothing: expected a finite real of at least 0" (var-smoothing -0.5)
                                                           (epsilon 0.0)
                                                           (raw-var (f64-matrix 2 1 1.0 0.0)))
    ("var-smoothing: expected a finite real of at least 0" (var-smoothing -0.5)
                                                           (epsilon 1.7e308)
                                                           (raw-var (f64-matrix 2 1 1.0 1.7e308)))
    ("raw-var: too little variance, even with epsilon" (raw-var (f64-matrix 2 1 1.0 0.0))
                                                       (epsilon 0.0)
                                                       (priors ,(priors-items 1.0)))
    ("raw-var: a variance with epsilon is not finite" (raw-var (f64-matrix 2 1 1.0 1.7e308))
                                                      (epsilon 1.7e308)
                                                      (priors ,(priors-items 1.0)))))

(test-case "a forged file with two problems is refused with the first one's message"
  (check-all-refusals (forged-refusals twice-forged)))

(define (by-hand . overrides)
  (define (value-of key default)
    (setting overrides key default))
  (define (matrix-of key default)
    (match (value-of key default)
      ['int64 (blank-matrix 2 1 'int64)]
      [rows (list*->host-matrix rows)]))
  (define classes (value-of 'labels '(a b)))
  (define priors (value-of 'priors #f))
  (assembled (encode-labels 'by-hand classes (length classes))
             (list->host-vector (value-of 'class-count '(2.0 3.0)))
             (matrix-of 'theta '((1.0) (7.0)))
             (matrix-of 'theta-low '((0.0) (0.0)))
             (matrix-of 'raw-var '((1.0) (2.5)))
             (value-of 'epsilon 0.0)
             (value-of 'var-smoothing 0.0)
             (and priors (list->host-vector priors))))

(test-case "a theta-low changes no prediction, and stays in the saved fit"
  (define X (list*->host-matrix '((0) (3.9) (4.1) (8))))
  (define (predicted m)
    (->data (gaussian-nb-predict-proba m X)))
  (define low (list (list (expt 2.0 -54)) (list (- (expt 2.0 -51)))))
  (define with-low (by-hand `(theta-low ,low)))
  (check-equal? (gaussian-nb-predict with-low X) (gaussian-nb-predict (by-hand) X))
  (check-equal? (predicted with-low) (predicted (by-hand)))
  (check-equal? (->data (gaussian-nb-result-theta-low (reloaded with-low))) low)
  (check-equal? (model->bytes (reloaded with-low)) (model->bytes with-low)))

(define mistyped "expected float64 arrays and flonums")
(define small "raw-var: too little variance, even with epsilon")

(define disagreeing
  `(("class-count: expected 1 elements, one for each class, got 2" (labels (a)))
    ("class-count: expected 2 elements, one for each class, got 1" (class-count (2.0)))
    ("class-count: expected finite counts of more than 0" (class-count (2.0 0.0)))
    ("theta: expected 2 rows, one for each class, got 1" (theta ((1.0))))
    ("theta: expected finite values" (theta ((1.0) (+nan.0))))
    ("theta-low: expected the shape of theta, 2 by 1, got 2 by 2" (theta-low ((0.0 0.0) (0.0 0.0))))
    ("theta-low: expected finite values" (theta-low ((0.0) (+inf.0))))
    (,too-large (theta-low ((0.0) (-1e-3))))
    ("raw-var: expected the shape of theta, 2 by 1, got 2 by 2" (raw-var ((1.0 2.0) (3.0 4.0))))
    ("raw-var: expected finite values of at least 0" (raw-var ((1.0) (-1.0))))
    ("epsilon: expected a finite real of at least 0" (epsilon -0.5))
    ("var-smoothing: expected a finite real of at least 0" (var-smoothing +inf.0))
    (,small (raw-var ((1.0) (0.0))))
    (,small (raw-var ((1.0) (1e-310))))
    ("raw-var: a variance with epsilon is not finite" (epsilon 1.7e308) (raw-var ((1.0) (1.7e308))))
    ("priors: expected 2 elements, got 1" (priors (1.0)))
    ("priors: expected a sum of 1, got 1.5" (priors (0.5 1.0)))
    (,mistyped (epsilon 0) (labels (a)))
    (,mistyped (class-count (2 3)))
    (,mistyped (theta int64))
    ("theta-low: expected a float64 host-matrix" (theta-low int64))
    (,mistyped (raw-var int64))
    (,mistyped (epsilon 0))
    (,mistyped (var-smoothing 1/2))
    (,mistyped (priors (0 1)))))

(test-case "a result made by hand whose fields are wrong or disagree is refused where it is made"
  (check-true (gaussian-nb-result? (by-hand)))
  (check-all-refusals (for/list ([row (in-list disagreeing)])
                        (match-define (cons message overrides) row)
                        (cons (string-append "gaussian-nb-result: " message)
                              (lambda () (apply by-hand overrides))))))

(test-case "a fit whose variance is changed to 0 cannot be saved"
  (define fitted (gaussian-nb-fit (noise 60 3 #:seed 4) (cycle 60 'a 'b 'c) #:var-smoothing 0))
  (ptr-set! (host-matrix-memory (gaussian-nb-result-raw-var fitted)) _double 4 0.0)
  (check-refusals [(string-append "model->bytes: gaussian-nb-result: " small) (model->bytes fitted)]))

(test-case "a count of 2^62 ends early with under 1 MB allocated"
  (define endless `(count ,(expt 2 62)))
  (for ([forged (in-list (list (items `(class-count ,endless)) (items `(priors ((u8 1) ,endless)))))])
    (check-cheap-refusals [(invalid "it ends early") (bytes->model (sealed forged))])))
