#lang racket/base

(require (only-in ffi/unsafe
                  _double
                  _fun
                  _int
                  _int64
                  _pointer
                  define-cstruct
                  ptr-ref
                  void/reference-sink)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  flvector->host-matrix
                  host-matrix->flvector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-ref
                  host-matrix-rows
                  host-vector->float64
                  host-vector->list
                  host-vector-length
                  host-vector-memory
                  host-vector-ref
                  list->host-vector)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels
                  decode-labels
                  encode-labels
                  labels->codes
                  labels-classes
                  labels-problem)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars
                  all-finite?
                  check-length
                  check-matrix
                  check-nonnegative
                  check-result
                  check-width
                  float64-matrix?
                  float64-vector?
                  shares-problem
                  shown)
         (only-in racket/flonum fl+ fl< fl<= fl= flvector-length for/flvector in-flvector)
         (only-in racket/match match-define))

(provide gaussian-nb-fit
         gaussian-nb-params
         gaussian-nb-predict
         gaussian-nb-predict-proba
         gaussian-nb-result-priors
         gaussian-nb-result-raw-var
         gaussian-nb-result-theta-low
         gaussian-nb-result-var-smoothing)

(define-result gaussian-nb-result
               (labels class-count theta theta-low raw-var epsilon var-smoothing priors)
               #:problem gaussian-nb-problem
               #:public (classes class-count class-prior theta var epsilon n-features-in))

(define-hyperparameters gaussian-nb-params
  [priors #f]
  [var-smoothing 1e-9])

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-classes _int64]
   [var-smoothing _double])
  #:malloc-mode 'atomic-interior)

(define-cstruct _model
  ([theta _pointer]
   [var _pointer]
   [prior _pointer]
   [n-classes _int64]
   [n-features _int64])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-gaussian-nb-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer _pointer
       -> _int))

(define-native mlpackrkt-gaussian-nb-predict
               (_fun #:blocking? #t _pointer _model-pointer _pointer _int64 _int64 _pointer _pointer
                     -> _int))

;; 1 over a smaller variance is not always finite.
(define least-variance 2.2250738585072014e-308)

(define (smoothed raw-var epsilon)
  (define variances (host-matrix->flvector raw-var))
  (flvector->host-matrix
   (for/flvector #:length (flvector-length variances) ([v (in-flvector variances)]) (fl+ v epsilon))
   (host-matrix-rows raw-var)
   (host-matrix-cols raw-var)))

(define (shares class-count)
  (define counts (host-vector->list class-count))
  (define total (apply + counts))
  (list->host-vector (for/list ([n (in-list counts)])
                       (/ n total))))

(define priors-sum-tolerance (+ 1e-5 1e-8))

(define (priors-problem priors classes)
  (define given (host-vector-length priors))
  (if (= given classes)
      (shares-problem 'priors priors priors-sum-tolerance)
      (format "priors: expected ~a elements, got ~a" classes given)))

(define (check-priors who priors classes)
  (check-length who 'priors priors classes)
  (define converted (host-vector->float64 priors))
  (define problem (priors-problem converted classes))
  (when problem
    (raise-mlpack who "~a" problem))
  converted)

(define (check-varied who classes raw-var epsilon)
  (for ([class (in-list classes)]
        [code (in-naturals)])
    (for ([column (in-range (host-matrix-cols raw-var))])
      (when (fl< (fl+ (host-matrix-ref raw-var code column) epsilon) least-variance)
        (raise-mlpack who
                      "X: column ~a has too little variance in class ~a, even with var-smoothing"
                      column
                      (shown class))))))

(define (finite? v)
  (fl< -inf.0 v +inf.0))

(define (finite-from-0? v)
  (and (fl<= 0.0 v) (fl< v +inf.0)))

(define (size m)
  (* (host-matrix-rows m) (host-matrix-cols m)))

(define (variance-flaw raw-var epsilon)
  (define memory (host-matrix-memory raw-var))
  (for/fold ([flaw #f]) ([i (in-range (size raw-var))])
    (define v (ptr-ref memory _double i))
    (define with-epsilon (fl+ v epsilon))
    (cond
      [(not (finite-from-0? v)) 'invalid]
      [(fl< with-epsilon least-variance) (or flaw 'small)]
      [(not (finite? with-epsilon)) (or flaw 'infinite)]
      [else flaw])))

(define (variances-problem raw-var epsilon var-smoothing)
  (define flaw (variance-flaw raw-var epsilon))
  (cond
    [(eq? flaw 'invalid) "raw-var: expected finite values of at least 0"]
    [(not (finite-from-0? epsilon)) "epsilon: expected a finite real of at least 0"]
    [(not (finite-from-0? var-smoothing)) "var-smoothing: expected a finite real of at least 0"]
    [(eq? flaw 'small) "raw-var: too little variance, even with epsilon"]
    [(eq? flaw 'infinite) "raw-var: a variance with epsilon is not finite"]
    [else #f]))

(define (shape-problem key m theta)
  (define rows (host-matrix-rows theta))
  (define cols (host-matrix-cols theta))
  (define given-rows (host-matrix-rows m))
  (define given-cols (host-matrix-cols m))
  (and (not (and (= given-rows rows) (= given-cols cols)))
       (format "~a: expected the shape of theta, ~a by ~a, got ~a by ~a"
               key
               rows
               cols
               given-rows
               given-cols)))

(define (unchanged-by? theta low)
  (define means (host-matrix-memory theta))
  (define parts (host-matrix-memory low))
  (for/and ([i (in-range (size theta))])
    (define mean (ptr-ref means _double i))
    (fl= (fl+ mean (ptr-ref parts _double i)) mean)))

(define (theta-low-problem theta-low theta)
  (cond
    [(shape-problem 'theta-low theta-low theta)]
    [(not (all-finite? theta-low)) "theta-low: expected finite values"]
    [(not (unchanged-by? theta theta-low))
     "theta-low: expected values too small to change theta when added to it"]
    [else #f]))

(define (types-problem labels class-count theta theta-low raw-var epsilon var-smoothing priors)
  (cond
    [(labels-problem labels)]
    [(not (and (float64-vector? class-count)
               (float64-matrix? theta)
               (float64-matrix? raw-var)
               (flonum? epsilon)
               (flonum? var-smoothing)
               (or (not priors) (float64-vector? priors))))
     "expected float64 arrays and flonums"]
    [(not (float64-matrix? theta-low)) "theta-low: expected a float64 host-matrix"]
    [else #f]))

(define (values-problem classes class-count theta theta-low raw-var epsilon var-smoothing priors)
  (define counts (host-vector->list class-count))
  (define counted (length counts))
  (define rows (host-matrix-rows theta))
  (define cols (host-matrix-cols theta))
  (cond
    [(not (= counted classes))
     (format "class-count: expected ~a elements, one for each class, got ~a" classes counted)]
    [(not (and (for/and ([n (in-list counts)])
                 (fl< 0.0 n +inf.0))
               (finite? (apply + counts))))
     "class-count: expected finite counts of more than 0"]
    [(not (= rows classes))
     (format "theta: expected ~a rows, one for each class, got ~a" classes rows)]
    [(zero? cols) "theta: expected at least 1 column, got 0"]
    [(not (all-finite? theta)) "theta: expected finite values"]
    [(theta-low-problem theta-low theta)]
    [(shape-problem 'raw-var raw-var theta)]
    [(variances-problem raw-var epsilon var-smoothing)]
    [priors (priors-problem priors classes)]
    [else #f]))

(define (gaussian-nb-problem labels class-count theta theta-low raw-var epsilon var-smoothing priors)
  (or (types-problem labels class-count theta theta-low raw-var epsilon var-smoothing priors)
      (values-problem (length (labels-classes labels))
                      class-count
                      theta
                      theta-low
                      raw-var
                      epsilon
                      var-smoothing
                      priors)))

(define/who (gaussian-nb-fit who X y #:hyperparameters gaussian-nb-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define labels (encode-labels who y rows))
  (define classes (labels-classes labels))
  (define n-classes (length classes))
  (check-nonnegative who 'var-smoothing var-smoothing)
  (define smoothing (real->double-flonum var-smoothing))
  (define given (and priors (check-priors who priors n-classes)))
  (define options (make-options rows cols n-classes smoothing))
  (define codes (labels->codes labels))
  (define class-count (blank-vector n-classes 'float64))
  (define theta (blank-matrix n-classes cols))
  (define theta-low (blank-matrix n-classes cols))
  (define raw-var (blank-matrix n-classes cols))
  (define added (blank-vector 1 'float64))
  (call-native who
               (lambda (call)
                 (mlpackrkt-gaussian-nb-fit call
                                            options
                                            (host-matrix-memory X)
                                            (host-vector-memory codes)
                                            (host-vector-memory class-count)
                                            (host-matrix-memory theta)
                                            (host-matrix-memory raw-var)
                                            (host-vector-memory added))))
  (define epsilon (host-vector-ref added 0))
  (check-varied who classes raw-var epsilon)
  (define fields (list labels class-count theta theta-low raw-var epsilon smoothing given))
  (apply check-fields who gaussian-nb-problem fields)
  (apply gaussian-nb-result fields))

(define (fitted who result)
  (check-result who 'gaussian-nb-result gaussian-nb-result? result)
  result)

(define/who (gaussian-nb-result-classes who result)
  (labels-classes (gaussian-nb-result-labels (fitted who result))))

(define/who (gaussian-nb-result-class-prior who result)
  (match-define (gaussian-nb-result _ class-count _ _ _ _ _ priors) (fitted who result))
  (or priors (shares class-count)))

(define/who (gaussian-nb-result-var who result)
  (match-define (gaussian-nb-result _ _ _ _ raw-var epsilon _ _) (fitted who result))
  (smoothed raw-var epsilon))

(define/who (gaussian-nb-result-n-features-in who result)
  (host-matrix-cols (gaussian-nb-result-theta (fitted who result))))

(define (checked who result X)
  (check-width who 'X X (host-matrix-cols (gaussian-nb-result-theta (fitted who result))))
  result)

(define (classify who result X #:labels [codes #f] #:probabilities [probabilities #f])
  (define theta (gaussian-nb-result-theta result))
  (define var (gaussian-nb-result-var result))
  (define prior (gaussian-nb-result-class-prior result))
  (define model
    (make-model (host-matrix-memory theta)
                (host-matrix-memory var)
                (host-vector-memory prior)
                (host-matrix-rows theta)
                (host-matrix-cols theta)))
  (call-native who
               (lambda (call)
                 (begin0 (mlpackrkt-gaussian-nb-predict call
                                                        model
                                                        (host-matrix-memory X)
                                                        (host-matrix-rows X)
                                                        (host-matrix-cols X)
                                                        (and codes (host-vector-memory codes))
                                                        (and probabilities
                                                             (host-matrix-memory probabilities)))
                   (void/reference-sink theta var prior model)))))

(define/who (gaussian-nb-predict-proba who result X)
  (match-define (gaussian-nb-result _ class-count _ _ _ _ _ _) (checked who result X))
  (define probabilities (blank-matrix (host-matrix-rows X) (host-vector-length class-count)))
  (classify who result X #:probabilities probabilities)
  probabilities)

(define/who (gaussian-nb-predict who result X)
  (match-define (gaussian-nb-result labels _ _ _ _ _ _ _) (checked who result X))
  (define codes (blank-vector (host-matrix-rows X) 'int64))
  (classify who result X #:labels codes)
  (decode-labels labels (host-vector->list codes)))

(module+ checks
  (provide check-priors
           check-varied
           finite?))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in mlpack/core/private/labels labels-codec))
  (provide gaussian-nb-result)
  (define-model-kind gaussian-nb-kind
                     gaussian-nb-result
                     #:problem gaussian-nb-problem
                     [labels (codec labels-codec)]
                     [class-count float64-vector]
                     [theta float64-matrix]
                     [theta-low float64-matrix]
                     [raw-var float64-matrix]
                     [epsilon flonum]
                     [var-smoothing flonum]
                     [priors (or-false float64-vector)]))
