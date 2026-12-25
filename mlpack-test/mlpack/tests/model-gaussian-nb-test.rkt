#lang racket/base

(require mlpack
         (only-in mlpack/core/private/labels encode-labels)
         (only-in mlpack/naive-bayes/private/gaussian-nb
                  gaussian-nb-result-priors
                  gaussian-nb-result-raw-var
                  gaussian-nb-result-var-smoothing)
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model)
                  [gaussian-nb-result assembled])
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-cheap-refusals check-refusals noise)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s sealed setting two-classes)
         (only-in "private/model-laws.rkt" check-reloaded reloaded)
         (only-in "private/model-probes.rkt" ->data))

(define queries (noise 50 3 #:seed 5))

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
                     gaussian-nb-result-var-smoothing
                     gaussian-nb-result-priors))
          (map (lambda (predict) (->data (predict m queries)))
               (list gaussian-nb-predict gaussian-nb-predict-proba))))

(define (labels-of . classes)
  (for/list ([_ (in-range 60)]
             [class (in-cycle classes)])
    class))

(test-case "a saved and loaded fit is the fitted one to the bit, and saves to the same bytes"
  (for* ([y (in-list (list (labels-of 'a 'b 'c)
                           (labels-of "a" "b" "c")
                           (labels-of 0 1 2)
                           (list->host-vector (labels-of 0 1 2))))]
         [priors (in-list (list #f (list->host-vector '(0.2 0.7 0.1))))])
    (define fitted (gaussian-nb-fit (noise 60 3 #:seed 4) y #:priors priors #:var-smoothing 1e-3))
    (check-reloaded observed fitted)
    (check-equal? (model->bytes (reloaded fitted)) (model->bytes fitted))))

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
    ("theta: expected at least 1 column, got 0" (theta (f64-matrix 2 0)) (raw-var (f64-matrix 2 0)))
    ("theta: expected finite values" (theta (f64-matrix 2 1 1.0 +nan.0)))
    ("theta: expected finite values" (theta (f64-matrix 2 1 -inf.0 7.0)))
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
    ("raw-var: a variance with epsilon is 0 or not finite" (raw-var (f64-matrix 2 1 1.0 0.0))
                                                           (epsilon 0.0))
    ("raw-var: a variance with epsilon is 0 or not finite" (raw-var (f64-matrix 2 1 1.0 1e-310))
                                                           (epsilon 0.0))
    ("raw-var: a variance with epsilon is 0 or not finite" (raw-var (f64-matrix 2 1 1.0 1.7e308))
                                                           (epsilon 1.7e308))
    ("priors: expected 2 elements, got 1" (priors ,(priors-items 1.0)))
    ("priors: expected 2 elements, got 3" (priors ,(priors-items 0.5 0.25 0.25)))
    ("priors: expected finite values, got +nan.0 at element 1" (priors ,(priors-items 1.0 +nan.0)))
    ("priors: expected finite values, got +inf.0 at element 0" (priors ,(priors-items +inf.0 0.5)))
    ("priors: expected values of at least 0, got -0.5 at element 1" (priors ,(priors-items 1.5 -0.5)))
    ("priors: expected a sum of 1, got 1.5" (priors ,(priors-items 0.5 1.0)))))

(test-case "each forged problem is refused with its message on loading"
  (check-all-refusals (for/list ([problem (in-list forged)])
                        (match-define (cons message overrides) problem)
                        (cons (invalid "gaussian-nb-result" message)
                              (lambda () (bytes->model (sealed (apply items overrides))))))))

(define (by-hand #:class-count [class-count '(2.0 3.0)]
                 #:theta [theta '((1.0) (7.0))]
                 #:raw-var [raw-var '((1.0) (2.5))]
                 #:priors [priors #f])
  (assembled (encode-labels 'by-hand '(a b) 2)
             (list->host-vector class-count)
             (list*->host-matrix theta)
             (list*->host-matrix raw-var)
             0.0
             0.0
             (and priors (list->host-vector priors))))

(test-case "a result with a problem cannot be saved"
  (define unsavable "model->bytes: gaussian-nb-result: ")
  (check-refusals [(string-append unsavable
                                  "class-count: expected 2 elements, one for each class, got 1")
                   (model->bytes (by-hand #:class-count '(2.0)))]
                  [(string-append unsavable "theta: expected finite values")
                   (model->bytes (by-hand #:theta '((1.0) (+nan.0))))]
                  [(string-append unsavable "raw-var: a variance with epsilon is 0 or not finite")
                   (model->bytes (by-hand #:raw-var '((1.0) (0.0))))]
                  [(string-append unsavable "priors: expected a sum of 1, got 1.5")
                   (model->bytes (by-hand #:priors '(0.5 1.0)))]))

(test-case "a count of 2^62 ends early with under 1 MB allocated"
  (define endless `(count ,(expt 2 62)))
  (for ([forged (in-list (list (items `(class-count ,endless)) (items `(priors ((u8 1) ,endless)))))])
    (check-cheap-refusals [(invalid "it ends early") (bytes->model (sealed forged))])))
