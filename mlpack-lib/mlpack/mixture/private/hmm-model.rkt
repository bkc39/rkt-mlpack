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
                  copy-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-matrix?
                  host-vector->list
                  host-vector-dtype
                  host-vector-length
                  host-vector-memory
                  host-vector-ref
                  host-vector?
                  list->host-vector
                  vector-prefix)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-length
                  check-matrix
                  check-nonnegative
                  check-width
                  count-problem)
         (only-in racket/math nan?)
         (only-in "gaussians.rkt" covariance-cells))

(provide (struct-out model)
         ask-model
         blank-chain
         blank-gaussian-model
         chain-problem
         check-as-start
         check-asked
         check-cells
         check-components
         check-n-components
         check-sequences
         check-symbols
         copied-chain
         largest-symbol
         rows-of
         sample-model
         shares-table-problem
         stopping-problem
         train)

;; The arrays that the shim reads, and a fit writes. means and block are #f for symbols,
;; emissionprob for Gaussians, and weights for all but mixtures. means and block are laid
;; out as C reads them.
(struct model (kind n-features startprob transmat weights means block emissionprob))

(define-cstruct _sequences
  ([rows _pointer]
   [symbols _pointer]
   [lengths _pointer]
   [n-rows _int64]
   [n-features _int64]
   [n-sequences _int64])
  #:malloc-mode 'atomic-interior)

(define-cstruct _hmm
  ([startprob _pointer]
   [transmat _pointer]
   [weights _pointer]
   [means _pointer]
   [covariances _pointer]
   [emissionprob _pointer]
   [emission _int64]
   [n-components _int64]
   [n-mix _int64]
   [n-features _int64])
  #:malloc-mode 'atomic-interior)

(define-cstruct _options
  ([n-iter _int64]
   [random-state _int64]
   [given _int64]
   [tol _double]
   [reg-covar _double])
  #:malloc-mode 'atomic-interior)

(define-native mlpackrkt-hmm-fit
               (_fun #:blocking?
                     #t
                     _pointer
                     _options-pointer
                     _sequences-pointer
                     _pointer
                     _hmm-pointer
                     _pointer
                     _pointer
                     _pointer
                     -> _int))

(define-native
 mlpackrkt-hmm-predict
 (_fun #:blocking? #t _pointer _hmm-pointer _sequences-pointer _pointer _pointer _pointer _pointer
       -> _int))

(define-native mlpackrkt-hmm-sample
               (_fun #:blocking? #t _pointer _hmm-pointer _int64 _int64 _pointer _pointer _pointer
                     -> _int))

(define kind-codes (hasheq 'full 0 'diag 1 'categorical 2))

(define (matrix-memory m)
  (and m (host-matrix-memory m)))

(define (states-of m)
  (host-vector-length (model-startprob m)))

(define (call-with-model who m entry)
  (define weights (model-weights m))
  (define hmm
    (make-hmm (host-vector-memory (model-startprob m))
              (host-matrix-memory (model-transmat m))
              (matrix-memory weights)
              (matrix-memory (model-means m))
              (matrix-memory (model-block m))
              (matrix-memory (model-emissionprob m))
              (hash-ref kind-codes (model-kind m))
              (states-of m)
              (if weights
                  (host-matrix-cols weights)
                  1)
              (model-n-features m)))
  (call-native who
               (lambda (call)
                 (begin0 (entry call hmm)
                   (void/reference-sink m hmm)))))

(define (call-with-sequences who m X lengths entry)
  (define rows (rows-of X))
  (define each (list->host-vector (or lengths (list rows)) #:dtype 'int64))
  (define matrix? (host-matrix? X))
  (define sequences
    (make-sequences (and matrix? (host-matrix-memory X))
                    (and (not matrix?) (host-vector-memory X))
                    (host-vector-memory each)
                    rows
                    (model-n-features m)
                    (host-vector-length each)))
  (call-with-model who
                   m
                   (lambda (call hmm)
                     (begin0 (entry call hmm sequences)
                       (void/reference-sink X each sequences)))))

(define (rows-of X)
  (if (host-matrix? X)
      (host-matrix-rows X)
      (host-vector-length X)))

(define (blank-chain n-components)
  (values (blank-vector n-components 'float64) (blank-matrix n-components n-components)))

(define (blank-gaussian-model n-components covariance-type cols #:n-mix [n-mix #f])
  (define-values (startprob transmat) (blank-chain n-components))
  (define gaussians (* n-components (or n-mix 1)))
  (model covariance-type
         cols
         startprob
         transmat
         (and n-mix (blank-matrix n-components n-mix))
         (blank-matrix gaussians cols)
         (blank-matrix gaussians (covariance-cells covariance-type cols))
         #f))

(define (copied-chain startprob transmat)
  (values (vector-prefix startprob (host-vector-length startprob)) (copy-matrix transmat)))

(define (check-sequences who kind X lengths)
  (check-rows who kind X)
  (check-lengths who X lengths))

(define (check-rows who kind X)
  (cond
    [(eq? kind 'categorical)
     (unless (int64-vector? X)
       (raise-mlpack who "X: expected an int64 host-vector, got ~e" X))
     (when (zero? (host-vector-length X))
       (raise-mlpack who "X: expected at least 1 element, got 0"))]
    [else
     (check-matrix who 'X X)
     (when (zero? (host-matrix-rows X))
       (raise-mlpack who "X: expected at least 1 row, got 0"))
     (when (zero? (host-matrix-cols X))
       (raise-mlpack who "X: expected at least 1 column, got 0"))]))

(define (int64-vector? v)
  (and (host-vector? v) (eq? (host-vector-dtype v) 'int64)))

(define (check-lengths who X lengths)
  (unless (or (not lengths) (and (list? lengths) (andmap exact-positive-integer? lengths)))
    (raise-mlpack who "lengths: expected a list of positive integers or #f, got ~e" lengths))
  (define rows (rows-of X))
  (define sum (apply + (or lengths (list rows))))
  (unless (= sum rows)
    (raise-mlpack who
                  "lengths: expected a sum of ~a, the ~a of X, got ~e"
                  rows
                  (if (host-matrix? X) "rows" "elements")
                  sum)))

(define (check-n-components who n-components startprob)
  (check-as-start who 'n-components n-components (host-vector-length startprob) "the states"))

(define (check-as-start who key got want what)
  (unless (equal? got want)
    (raise-mlpack who "~a: expected ~a, ~a of warm-start, got ~e" key want what got)))

;; 1 GiB. The system may promise a table that it cannot give.
(define most-cells (expt 2 27))

(define (check-cells who key rows cols #:what [what "probabilities"] #:for [cause ""])
  (unless (<= (* rows cols) most-cells)
    (raise-mlpack who
                  "~a: a table of ~a by ~a ~a~a is too large, expected at most ~a"
                  key
                  rows
                  cols
                  what
                  cause
                  most-cells)))

;; A component takes 1.2 to 1.6 KB beside its numbers.
(define most-components (expt 2 19))

(define (check-components who n-components n-mix)
  (unless (<= (* n-components n-mix) most-components)
    (raise-mlpack who
                  "n-mix: ~a by ~a components are too many, expected at most ~a"
                  n-components
                  n-mix
                  most-components)))

(define (largest-symbol X)
  (define memory (host-vector-memory X))
  (for/fold ([largest 0]
             [element 0])
            ([i (in-range (host-vector-length X))])
    (define symbol (ptr-ref memory _int64 i))
    (if (> symbol largest)
        (values symbol i)
        (values largest element))))

(define (check-integers who key what v most)
  (define memory (host-vector-memory v))
  (for ([i (in-range (host-vector-length v))])
    (define n (ptr-ref memory _int64 i))
    (unless (<= 0 n most)
      (raise-mlpack who "~a: expected ~a from 0 to ~a, got ~a at element ~a" key what most n i))))

(define (check-symbols who X n-features)
  (check-integers who 'X "symbols" X (sub1 n-features)))

(define (check-training who
                        X
                        #:given? given?
                        #:states states
                        #:least-rows least-rows
                        #:n-components n-components
                        #:tol tol
                        #:reg-covar [reg-covar 0]
                        #:n-iter n-iter
                        #:random-state random-state)
  (check-nonnegative who 'tol tol)
  (check-nonnegative who 'reg-covar reg-covar)
  (check-count who 'n-iter n-iter #:least 0)
  (check-count who 'random-state random-state #:least 0)
  (when states
    (when given?
      (raise-mlpack who "states: expected #f with a warm-start"))
    (check-states who states (rows-of X) n-components least-rows)))

(define (check-states who states rows n-components least-rows)
  (unless (int64-vector? states)
    (raise-mlpack who "states: expected an int64 host-vector or #f, got ~e" states))
  (check-length who 'states states rows)
  (check-integers who 'states "values" states (sub1 n-components))
  (define counts (make-hasheqv))
  (for ([state (in-list (host-vector->list states))])
    (hash-update! counts state add1 0))
  (for ([state (in-range n-components)]
        #:unless (hash-has-key? counts state))
    (raise-mlpack who "states: no row is in state ~a" state))
  (for ([state (in-range n-components)]
        #:do [(define count (hash-ref counts state))]
        #:when (< count least-rows))
    (raise-mlpack who
                  "states: expected at least ~a rows in state ~a, got ~a"
                  least-rows
                  state
                  count)))

(define (train who
               X
               make-model
               #:given? given?
               #:lengths lengths
               #:states states
               #:least-rows [least-rows 1]
               #:n-components n-components
               #:tol tol
               #:reg-covar [reg-covar 0]
               #:n-iter n-iter
               #:random-state random-state)
  (check-training who
                  X
                  #:given? given?
                  #:states states
                  #:least-rows least-rows
                  #:n-components n-components
                  #:tol tol
                  #:reg-covar reg-covar
                  #:n-iter n-iter
                  #:random-state random-state)
  (define m (make-model))
  (define stopping
    (fit-model who
               m
               X
               #:lengths lengths
               #:states states
               #:given? given?
               #:tol tol
               #:reg-covar reg-covar
               #:n-iter n-iter
               #:random-state random-state))
  (values m stopping))

(define (fit-model who
                   m
                   X
                   #:lengths lengths
                   #:states states
                   #:given? given?
                   #:tol tol
                   #:reg-covar [reg-covar 0]
                   #:n-iter n-iter
                   #:random-state random-state)
  (define options
    (make-options n-iter
                  random-state
                  (if given? 1 0)
                  (real->double-flonum tol)
                  (real->double-flonum reg-covar)))
  (define log-likelihood (blank-vector 1 'float64))
  (define steps (blank-vector 1 'int64))
  (define converged (blank-vector 1 'int64))
  (call-with-sequences who
                       m
                       X
                       lengths
                       (lambda (call hmm sequences)
                         (mlpackrkt-hmm-fit call
                                            options
                                            sequences
                                            (and states (host-vector-memory states))
                                            hmm
                                            (host-vector-memory log-likelihood)
                                            (host-vector-memory steps)
                                            (host-vector-memory converged))))
  (list (= (host-vector-ref converged 0) 1)
        (host-vector-ref steps 0)
        (host-vector-ref log-likelihood 0)))

(define (check-asked who m X lengths)
  (define n-features (model-n-features m))
  (check-rows who (model-kind m) X)
  (if (host-matrix? X)
      (check-width who 'X X n-features)
      (check-symbols who X n-features))
  (check-lengths who X lengths))

(define (ask-model who
                   m
                   X
                   lengths
                   #:path [path #f]
                   #:log-probability [log-probability #f]
                   #:probabilities [probabilities #f]
                   #:log-likelihood [log-likelihood #f])
  (call-with-sequences who
                       m
                       X
                       lengths
                       (lambda (call hmm sequences)
                         (mlpackrkt-hmm-predict
                          call
                          hmm
                          sequences
                          (and path (host-vector-memory path))
                          (and log-probability (host-vector-memory log-probability))
                          (matrix-memory probabilities)
                          (and log-likelihood (host-vector-memory log-likelihood))))))

(define (sample-model who m n-samples random-state)
  (define symbols? (eq? (model-kind m) 'categorical))
  (define drawn
    (if symbols?
        (blank-vector n-samples 'int64)
        (blank-matrix n-samples (model-n-features m))))
  (define states (blank-vector n-samples 'int64))
  (call-with-model who
                   m
                   (lambda (call hmm)
                     (mlpackrkt-hmm-sample call
                                           hmm
                                           random-state
                                           n-samples
                                           (and (not symbols?) (host-matrix-memory drawn))
                                           (and symbols? (host-vector-memory drawn))
                                           (host-vector-memory states))))
  (values drawn states))

(define sum-tolerance 1e-8)

(define (rows-problem key memory rows cols #:where [where (lambda (_) "")])
  (define (every? ok?)
    (for/and ([i (in-range (* rows cols))])
      (ok? (ptr-ref memory _double i))))
  (cond
    [(not (every? rational?)) (format "~a: expected finite values" key)]
    [(not (every? (lambda (p) (>= p 0.0)))) (format "~a: expected values of at least 0" key)]
    [else
     (for*/first ([row (in-range rows)]
                  [sum (in-value (for/fold ([sum 0.0]) ([col (in-range cols)])
                                   (+ sum (ptr-ref memory _double (+ (* row cols) col)))))]
                  #:when (> (abs (- sum 1.0)) sum-tolerance))
       (format "~a: expected a sum of 1~a, got ~a" key (where row) sum))]))

(define (table-problem key m)
  (rows-problem key
                (host-matrix-memory m)
                (host-matrix-rows m)
                (host-matrix-cols m)
                #:where (lambda (row) (format " in row ~a" row))))

;; What is wrong with the probabilities of the states, or #f, once both are float64 arrays.
(define (chain-problem startprob transmat)
  (define states (host-vector-length startprob))
  (define rows (host-matrix-rows transmat))
  (define cols (host-matrix-cols transmat))
  (cond
    [(zero? states) "startprob: expected at least 1 element, got 0"]
    [(rows-problem 'startprob (host-vector-memory startprob) 1 states)]
    [(not (= rows cols states))
     (format "transmat: expected ~a by ~a, got ~a by ~a" states states rows cols)]
    [else (table-problem 'transmat transmat)]))

(define (shares-table-problem key m states)
  (define rows (host-matrix-rows m))
  (cond
    [(not (= rows states))
     (format "~a: expected ~a rows, one for each state, got ~a" key states rows)]
    [(zero? (host-matrix-cols m)) (format "~a: expected at least 1 column, got 0" key)]
    [else (table-problem key m)]))

(define (stopping-problem n-iter log-likelihood)
  (cond
    [(count-problem 'n-iter n-iter #:least 0)]
    [(nan? log-likelihood) "log-likelihood: expected a number, got +nan.0"]
    [else #f]))
