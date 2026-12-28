#lang racket/base

(require (only-in mlpack/core/private/array
                  blank-matrix
                  copy-matrix
                  host-matrix-cols
                  host-matrix-rows
                  host-matrix?
                  host-vector-length)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-width
                  choice-code
                  float64-matrix?
                  float64-vector?)
         (only-in racket/list append* first)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/sequence in-slice)
         (only-in "gaussians.rkt"
                  block->matrices
                  check-covariance-type
                  covariance-cells
                  covariance-type-codes
                  covariances?
                  gaussians-problem
                  packed
                  type-of)
         (only-in "hmm-model.rkt"
                  blank-chain
                  chain-problem
                  check-cells
                  check-n-components
                  check-sequences
                  copied-chain
                  model
                  shares-table-problem
                  stopping-problem
                  train))

(provide gmm-hmm-fit
         gmm-hmm-model
         gmm-hmm-params)

(define-result gmm-hmm-result
               (startprob transmat weights means covariances converged n-iter log-likelihood)
               #:problem gmm-hmm-problem)

(define (list-of? ok? v)
  (and (list? v) (andmap ok? v)))

(define (gmm-hmm-problem startprob transmat weights means covariances converged n-iter log-likelihood)
  (cond
    [(not (and (float64-vector? startprob)
               (float64-matrix? transmat)
               (float64-matrix? weights)
               (list-of? float64-matrix? means)
               (list-of? covariances? covariances)
               (boolean? converged)
               (exact-integer? n-iter)
               (flonum? log-likelihood)))
     "expected float64 arrays and lists of them, a boolean, a count and a flonum"]
    [(chain-problem startprob transmat)]
    [(mixtures-problem (host-vector-length startprob) weights means covariances)]
    [else (stopping-problem n-iter log-likelihood)]))

(define (mixtures-problem states weights means covariances)
  (cond
    [(shares-table-problem 'weights weights states)]
    [(count-of-states-problem 'means means states)]
    [(count-of-states-problem 'covariances covariances states)]
    [(means-problem (host-matrix-cols weights) means)]
    [(not (or (andmap host-matrix? covariances) (andmap list? covariances)))
     "covariances: expected one kind for all states"]
    [else
     (for/or ([state (in-range states)]
              [m (in-list means)]
              [c (in-list covariances)])
       (gaussians-problem (host-matrix-cols weights)
                          m
                          c
                          #:noun "component"
                          #:of (format " of state ~a" state)))]))

(define (count-of-states-problem key of-states states)
  (define count (length of-states))
  (and (not (= count states))
       (format "~a: expected ~a matrices, one for each state, got ~a" key states count)))

(define (means-problem n-mix means)
  (define cols (host-matrix-cols (first means)))
  (for/first ([m (in-list means)]
              [state (in-naturals)]
              #:unless (and (= (host-matrix-rows m) n-mix) (= (host-matrix-cols m) cols)))
    (format "means: expected ~a by ~a for state ~a, got ~a by ~a"
            n-mix
            cols
            state
            (host-matrix-rows m)
            (host-matrix-cols m))))

(define-hyperparameters gmm-hmm-params
  [warm-start #f]
  [n-components
   (if (gmm-hmm-result? warm-start)
       (host-vector-length (gmm-hmm-result-startprob warm-start))
       1)]
  [n-mix
   (if (gmm-hmm-result? warm-start)
       (host-matrix-cols (gmm-hmm-result-weights warm-start))
       1)]
  [covariance-type
   (if (gmm-hmm-result? warm-start)
       (type-of-all (gmm-hmm-result-covariances warm-start))
       'diag)]
  [tol 1e-2]
  [reg-covar 1e-6]
  [n-iter 10]
  [random-state 0])

(define type-of-all
  (match-lambda
    [(cons of-first-state _) (type-of of-first-state)]))

(define (starting who warm-start X n-components n-mix covariance-type)
  (match warm-start
    [#f
     (check-count who 'n-components n-components #:most (host-matrix-rows X))
     (check-count who 'n-mix n-mix #:most (host-matrix-rows X))
     (choice-code who 'covariance-type covariance-type-codes covariance-type)
     (check-cells who 'n-components n-components n-components)
     (check-cells who 'n-mix n-components n-mix)
     (check-cells who
                  'n-mix
                  (* n-components n-mix)
                  (covariance-cells covariance-type (host-matrix-cols X))
                  #:what "covariances")
     (values #f (lambda () (blank-model n-components n-mix covariance-type (host-matrix-cols X))))]
    [(gmm-hmm-result startprob _ weights means covariances _ _ _)
     (check-width who 'X X (host-matrix-cols (first means)))
     (check-n-components who n-components startprob)
     (check-n-mix who n-mix weights)
     (choice-code who 'covariance-type covariance-type-codes covariance-type)
     (check-covariance-type who covariance-type (first covariances))
     (values #t (lambda () (gmm-hmm-model warm-start)))]
    [_ (raise-mlpack who "warm-start: expected a gmm-hmm-result or #f, got ~e" warm-start)]))

(define (check-n-mix who n-mix weights)
  (define components (host-matrix-cols weights))
  (unless (equal? n-mix components)
    (raise-mlpack who
                  "n-mix: expected ~a, the components of each state of warm-start, got ~e"
                  components
                  n-mix)))

(define (blank-model n-components n-mix covariance-type cols)
  (define-values (startprob transmat) (blank-chain n-components))
  (define gaussians (* n-components n-mix))
  (model covariance-type
         cols
         startprob
         transmat
         (blank-matrix n-components n-mix)
         (blank-matrix gaussians cols)
         (blank-matrix gaussians (covariance-cells covariance-type cols))
         #f))

;; In arrays of its own.
(define (gmm-hmm-model result)
  (match-define (gmm-hmm-result startprob transmat weights means covariances _ _ _) result)
  (define-values (startprob-copy transmat-copy) (copied-chain startprob transmat))
  (define type (type-of-all covariances))
  (model type
         (host-matrix-cols (first means))
         startprob-copy
         transmat-copy
         (copy-matrix weights)
         (packed means)
         (packed (case type
                   [(diag) covariances]
                   [else (append* covariances)]))
         #f))

(define (block->covariances block n-mix cols covariance-type)
  (case covariance-type
    [(diag) (block->matrices block n-mix cols)]
    [else
     (for/list ([of-state (in-slice n-mix (block->matrices block cols cols))])
       of-state)]))

(define/who (gmm-hmm-fit who
                         X
                         #:states [states #f]
                         #:lengths [lengths #f]
                         #:hyperparameters gmm-hmm-params)
  (check-sequences who 'gaussian X lengths)
  (define-values (given? make-model) (starting who warm-start X n-components n-mix covariance-type))
  (define-values (fitted stopping)
    (train who
           X
           make-model
           #:given? given?
           #:lengths lengths
           #:states states
           #:least-rows (max n-mix 2)
           #:n-components n-components
           #:tol tol
           #:reg-covar reg-covar
           #:n-iter n-iter
           #:random-state random-state))
  (match-define (model type cols startprob transmat weights means block _) fitted)
  (define fields
    (list* startprob
           transmat
           weights
           (block->matrices means n-mix cols)
           (block->covariances block n-mix cols type)
           stopping))
  (apply check-fields who gmm-hmm-problem fields)
  (apply gmm-hmm-result fields))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in "gaussians.rkt" covariances-codec))
  (define-model-kind gmm-hmm-kind
                     gmm-hmm-result
                     #:problem gmm-hmm-problem
                     [startprob float64-vector]
                     [transmat float64-matrix]
                     [weights float64-matrix]
                     [means (list-of float64-matrix)]
                     [covariances (list-of (codec covariances-codec))]
                     [converged boolean]
                     [n-iter count]
                     [log-likelihood flonum]))
