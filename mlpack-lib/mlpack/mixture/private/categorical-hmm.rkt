#lang racket/base

(require (only-in mlpack/core/private/array
                  blank-matrix
                  copy-matrix
                  host-matrix-cols
                  host-vector-length)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/scalars check-count float64-matrix? float64-vector?)
         (only-in racket/match match match-define)
         (only-in "hmm-model.rkt"
                  blank-chain
                  chain-problem
                  check-cells
                  check-n-components
                  check-sequences
                  check-symbols
                  check-training
                  copied-chain
                  fit-model
                  largest-symbol
                  model
                  shares-table-problem
                  stopping-problem))

(provide categorical-hmm-fit
         categorical-hmm-model
         categorical-hmm-params)

(define-result categorical-hmm-result
               (startprob transmat emissionprob converged n-iter log-likelihood)
               #:problem categorical-hmm-problem)

(define (categorical-hmm-problem startprob transmat emissionprob converged n-iter log-likelihood)
  (cond
    [(not (and (float64-vector? startprob)
               (float64-matrix? transmat)
               (float64-matrix? emissionprob)
               (boolean? converged)
               (exact-integer? n-iter)
               (flonum? log-likelihood)))
     "expected float64 arrays, a boolean, a count and a flonum"]
    [(chain-problem startprob transmat)]
    [(shares-table-problem 'emissionprob emissionprob (host-vector-length startprob))]
    [else (stopping-problem n-iter log-likelihood)]))

;; n-features is #f until a fit sees X.
(define-hyperparameters categorical-hmm-params
  [warm-start #f]
  [n-components
   (if (categorical-hmm-result? warm-start)
       (host-vector-length (categorical-hmm-result-startprob warm-start))
       1)]
  [n-features
   (and (categorical-hmm-result? warm-start)
        (host-matrix-cols (categorical-hmm-result-emissionprob warm-start)))]
  [tol 1e-2]
  [n-iter 10]
  [random-state 0])

;; How many symbols there are.
(define (checked-n-features who warm-start X n-components n-features)
  (match warm-start
    [#f
     (check-count who 'n-components n-components)
     (define symbols (or n-features (add1 (largest-symbol X))))
     (check-count who 'n-features symbols)
     (check-symbols who X symbols)
     (check-cells who 'n-features n-components symbols)
     symbols]
    [(categorical-hmm-result startprob _ emissionprob _ _ _)
     (check-n-components who n-components startprob)
     (define symbols (host-matrix-cols emissionprob))
     (unless (or (not n-features) (equal? n-features symbols))
       (raise-mlpack who
                     "n-features: expected ~a, the symbols of warm-start, got ~e"
                     symbols
                     n-features))
     (check-symbols who X symbols)
     symbols]
    [_ (raise-mlpack who "warm-start: expected a categorical-hmm-result or #f, got ~e" warm-start)]))

(define (blank-model n-components symbols)
  (define-values (startprob transmat) (blank-chain n-components))
  (model 'categorical symbols startprob transmat #f #f (blank-matrix n-components symbols)))

;; In arrays of its own.
(define (categorical-hmm-model result)
  (match-define (categorical-hmm-result startprob transmat emissionprob _ _ _) result)
  (define-values (startprob-copy transmat-copy) (copied-chain startprob transmat))
  (model 'categorical
         (host-matrix-cols emissionprob)
         startprob-copy
         transmat-copy
         #f
         #f
         (copy-matrix emissionprob)))

(define/who (categorical-hmm-fit who
                                 X
                                 #:states [states #f]
                                 #:lengths [lengths #f]
                                 #:hyperparameters categorical-hmm-params)
  (check-sequences who 'categorical X lengths)
  (define symbols (checked-n-features who warm-start X n-components n-features))
  (check-training who
                  X
                  #:warm-start warm-start
                  #:states states
                  #:n-components n-components
                  #:tol tol
                  #:n-iter n-iter
                  #:random-state random-state)
  (define fitted
    (if warm-start
        (categorical-hmm-model warm-start)
        (blank-model n-components symbols)))
  (define stopping
    (fit-model who
               fitted
               X
               #:lengths lengths
               #:states states
               #:given? (and warm-start #t)
               #:tol tol
               #:n-iter n-iter
               #:random-state random-state))
  (match-define (model _ _ startprob transmat _ _ emissionprob) fitted)
  (define fields (list* startprob transmat emissionprob stopping))
  (apply check-fields who categorical-hmm-problem fields)
  (apply categorical-hmm-result fields))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind))
  (define-model-kind categorical-hmm-kind
                     categorical-hmm-result
                     #:problem categorical-hmm-problem
                     [startprob float64-vector]
                     [transmat float64-matrix]
                     [emissionprob float64-matrix]
                     [converged boolean]
                     [n-iter count]
                     [log-likelihood flonum]))
