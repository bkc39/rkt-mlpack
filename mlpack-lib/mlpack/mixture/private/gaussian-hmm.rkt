#lang racket/base

(require (only-in mlpack/core/private/array
                  blank-matrix
                  copy-matrix
                  host-matrix-cols
                  host-matrix-rows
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
         (only-in racket/match match match-define)
         (only-in "gaussians.rkt"
                  block->covariances
                  check-covariance-type
                  copied-block
                  covariance-type-codes
                  gaussians-problem
                  type-of)
         (only-in "hmm-model.rkt"
                  blank-chain
                  chain-problem
                  check-cells
                  check-n-components
                  check-sequences
                  copied-chain
                  model
                  stopping-problem
                  train))

(provide gaussian-hmm-fit
         gaussian-hmm-model
         gaussian-hmm-params)

(define-result gaussian-hmm-result
               (startprob transmat means covariances converged n-iter log-likelihood)
               #:problem gaussian-hmm-problem)

(define (gaussian-hmm-problem startprob transmat means covariances converged n-iter log-likelihood)
  (cond
    [(not (and (float64-vector? startprob)
               (float64-matrix? transmat)
               (float64-matrix? means)
               (boolean? converged)
               (exact-integer? n-iter)
               (flonum? log-likelihood)))
     "expected float64 arrays, a boolean, a count and a flonum"]
    [(chain-problem startprob transmat)]
    [(gaussians-problem (host-vector-length startprob) means covariances #:noun "state")]
    [else (stopping-problem n-iter log-likelihood)]))

(define-hyperparameters gaussian-hmm-params
  [warm-start #f]
  [n-components
   (if (gaussian-hmm-result? warm-start)
       (host-vector-length (gaussian-hmm-result-startprob warm-start))
       1)]
  [covariance-type
   (if (gaussian-hmm-result? warm-start)
       (type-of (gaussian-hmm-result-covariances warm-start))
       'diag)]
  [tol 1e-2]
  [reg-covar 1e-6]
  [n-iter 10]
  [random-state 0])

(define (starting who warm-start X n-components covariance-type)
  (match warm-start
    [#f
     (check-count who 'n-components n-components #:most (host-matrix-rows X))
     (choice-code who 'covariance-type covariance-type-codes covariance-type)
     (check-cells who 'n-components n-components n-components)
     (values #f (lambda () (blank-model n-components covariance-type (host-matrix-cols X))))]
    [(gaussian-hmm-result startprob _ means covariances _ _ _)
     (check-width who 'X X (host-matrix-cols means))
     (check-n-components who n-components startprob)
     (choice-code who 'covariance-type covariance-type-codes covariance-type)
     (check-covariance-type who covariance-type covariances)
     (values #t (lambda () (gaussian-hmm-model warm-start)))]
    [_ (raise-mlpack who "warm-start: expected a gaussian-hmm-result or #f, got ~e" warm-start)]))

(define (blank-model n-components covariance-type cols)
  (define-values (startprob transmat) (blank-chain n-components))
  (define cells
    (case covariance-type
      [(diag) cols]
      [else (* cols cols)]))
  (model covariance-type
         cols
         startprob
         transmat
         #f
         (blank-matrix n-components cols)
         (blank-matrix n-components cells)
         #f))

;; In arrays of its own.
(define (gaussian-hmm-model result)
  (match-define (gaussian-hmm-result startprob transmat means covariances _ _ _) result)
  (define-values (startprob-copy transmat-copy) (copied-chain startprob transmat))
  (model (type-of covariances)
         (host-matrix-cols means)
         startprob-copy
         transmat-copy
         #f
         (copy-matrix means)
         (copied-block covariances)
         #f))

(define/who (gaussian-hmm-fit who
                              X
                              #:states [states #f]
                              #:lengths [lengths #f]
                              #:hyperparameters gaussian-hmm-params)
  (check-sequences who 'gaussian X lengths)
  (define-values (given? make-model) (starting who warm-start X n-components covariance-type))
  (define-values (fitted stopping)
    (train who
           X
           make-model
           #:given? given?
           #:lengths lengths
           #:states states
           #:n-components n-components
           #:tol tol
           #:reg-covar reg-covar
           #:n-iter n-iter
           #:random-state random-state))
  (match-define (model type cols startprob transmat _ means block _) fitted)
  (define covariances (block->covariances block cols #:diagonal? (eq? type 'diag)))
  (define fields (list* startprob transmat means covariances stopping))
  (apply check-fields who gaussian-hmm-problem fields)
  (apply gaussian-hmm-result fields))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in "gaussians.rkt" covariances-codec))
  (define-model-kind gaussian-hmm-kind
                     gaussian-hmm-result
                     #:problem gaussian-hmm-problem
                     [startprob float64-vector]
                     [transmat float64-matrix]
                     [means float64-matrix]
                     [covariances (codec covariances-codec)]
                     [converged boolean]
                     [n-iter count]
                     [log-likelihood flonum]))
