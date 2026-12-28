#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "hidden-markov-models"]{Hidden Markov models}

@declare-exporting[mlpack/mixture mlpack]

@(define ev (make-mlpack-eval))

A hidden Markov model takes the rows of a sequence to come from states that are not seen. Each
state gives rows of its own kind, and the next state depends only on the last one.

@defproc[(gaussian-hmm-fit [X host-matrix?]
                           [#:warm-start warm-start (or/c #f gaussian-hmm-result?) #f]
                           [#:states states (or/c #f host-vector?) #f]
                           [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f]
                           [#:n-components n-components exact-positive-integer?
                            (if warm-start
                                (host-vector-length (gaussian-hmm-result-startprob warm-start))
                                1)]
                           [#:covariance-type covariance-type (or/c 'diag 'full)
                            (if (and warm-start
                                     (list? (gaussian-hmm-result-covariances warm-start)))
                                'full
                                'diag)]
                           [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-2]
                           [#:reg-covar reg-covar (and/c (>=/c 0) (</c +inf.0)) 1e-6]
                           [#:n-iter n-iter exact-nonnegative-integer? 10]
                           [#:random-state random-state exact-nonnegative-integer? 0]
                           [#:params params (or/c #f hash?) #f])
         gaussian-hmm-result?]{

Fits a model in which each of @racket[n-components] states has a normal distribution, by
expectation maximisation. The rows of @racket[X] are in the order of time.

@examples[#:eval ev #:label #f
(define steps (list*->host-matrix '((0) (1) (0) (10) (11) (10) (0) (1) (1) (10))))
(define moves (gaussian-hmm-fit steps #:n-components 2))
(host-matrix->list* (gaussian-hmm-result-means moves))
(host-matrix->list* (gaussian-hmm-result-transmat moves))
]

With @racket[lengths], @racket[X] holds several sequences, one after the other:

@examples[#:eval ev #:label #f
(gaussian-hmm-result-transmat (gaussian-hmm-fit steps #:n-components 2 #:lengths '(6 4)))
]

With @racket[states], an @racket['int64] host vector of the state of each row, the fit counts
and does not search:

@examples[#:eval ev #:label #f
(define seen (list->host-vector '(0 0 0 1 1 1 0 0 0 1)))
(host-matrix->list*
 (gaussian-hmm-result-means (gaussian-hmm-fit steps #:states seen #:n-components 2)))
]

Otherwise the fit starts from the clusters of a k-means and from random transitions, both
seeded by @racket[random-state]. It stops when the log-likelihood changes by less than
@racket[tol], or after @racket[n-iter] steps, which are often too few: see
@racket[gaussian-hmm-result-converged]. It finds a local optimum, so another seed can give a
better fit. With @racket[warm-start] it continues from another fit, or from a result made by
hand. A transition of probability 0 there stays 0, unless a step finds that no row leaves its
state: all of that state's transitions then become equally likely. @racket[reg-covar] is added
to every variance.

A fit runs on one thread. On one long sequence it takes up to 3 times as long as hmmlearn by
default, and up to 7.7 times as long as hmmlearn with @tt{implementation="scaling"}. On many
short ones it takes 0.33 to 1.8 times as long as hmmlearn by default.}

@defproc[(gaussian-hmm-params [params (or/c #f hash?) #f]
                              [#:warm-start warm-start (or/c #f gaussian-hmm-result?) #f]
                              [#:n-components n-components exact-positive-integer? 1]
                              [#:covariance-type covariance-type (or/c 'diag 'full) 'diag]
                              [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-2]
                              [#:reg-covar reg-covar (and/c (>=/c 0) (</c +inf.0)) 1e-6]
                              [#:n-iter n-iter exact-nonnegative-integer? 10]
                              [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[gaussian-hmm-fit], as @racket[kmeans-params] makes those of
@racket[kmeans-fit]. @racket[_states] and @racket[_lengths] belong to the data and are not
among them. With a @racket[warm-start], the number of its states and the type of its
covariances are the defaults, so give it here and not beside @racket[#:params].

@examples[#:eval ev #:label #f
(define patient (gaussian-hmm-params #:n-components 2 #:n-iter 200 #:tol 1e-6))
(gaussian-hmm-result-converged (gaussian-hmm-fit steps #:params patient))
]}

@defstruct*[gaussian-hmm-result
            ([startprob host-vector?]
             [transmat host-matrix?]
             [means host-matrix?]
             [covariances (or/c host-matrix? (listof host-matrix?))]
             [converged boolean?]
             [n-iter exact-nonnegative-integer?]
             [log-likelihood flonum?])]{

A fit: the probability of each state at the start of a sequence; a row for each state, with
the probability of every state after it; a mean per row of @racket[means]; the covariances, as
in @racket[gaussian-mixture-result]; whether the fit stopped by @racket[_tol]; the steps it
took; and the log-likelihood of the fitted sequences.

@examples[#:eval ev #:label #f
(match-define (gaussian-hmm-result #:startprob #:n-iter #:log-likelihood) moves)
(list (host-vector->list startprob) n-iter log-likelihood)
]}

@defproc[(gmm-hmm-fit [X host-matrix?]
                      [#:warm-start warm-start (or/c #f gmm-hmm-result?) #f]
                      [#:states states (or/c #f host-vector?) #f]
                      [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f]
                      [#:n-components n-components exact-positive-integer?
                       (if warm-start
                           (host-vector-length (gmm-hmm-result-startprob warm-start))
                           1)]
                      [#:n-mix n-mix exact-positive-integer?
                       (if warm-start
                           (host-matrix-cols (gmm-hmm-result-weights warm-start))
                           1)]
                      [#:covariance-type covariance-type (or/c 'diag 'full)
                       (if (and warm-start
                                (list? (car (gmm-hmm-result-covariances warm-start))))
                           'full
                           'diag)]
                      [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-2]
                      [#:reg-covar reg-covar (and/c (>=/c 0) (</c +inf.0)) 1e-6]
                      [#:n-iter n-iter exact-nonnegative-integer? 10]
                      [#:random-state random-state exact-nonnegative-integer? 0]
                      [#:params params (or/c #f hash?) #f])
         gmm-hmm-result?]{

Like @racket[gaussian-hmm-fit], with a mixture of @racket[n-mix] normal distributions in each
state.

@examples[#:eval ev #:label #f
(define pairs (list*->host-matrix '((0) (4) (0) (4) (20) (24) (20) (24) (0) (4))))
(define mixed (gmm-hmm-fit pairs #:n-components 2 #:n-mix 2))
(map host-matrix->list* (gmm-hmm-result-means mixed))
(hmm-predict mixed pairs)
]

With @racket[states], the rows of each state are fitted as @racket[gaussian-mixture-fit] fits
them, so each state needs at least @racket[(max n-mix 2)] rows.

Otherwise the components start from a k-means within each state's cluster. If the cluster has
fewer rows than @racket[n-mix], some of them start with weight 0. A component of weight 0
stays at 0. A state that no row can be in keeps its mixture.

After a step a component's covariance is about its new mean; that of hmmlearn's @tt{GMMHMM} is
about the mean before the step. On one long sequence a fit takes up to 1.9 times as long as
@tt{GMMHMM} by default, and up to 2.0 times as long as @tt{GMMHMM} with
@tt{implementation="scaling"}. On many short ones it takes 0.11 to 0.35 times as long as
@tt{GMMHMM} by default.}

@defproc[(gmm-hmm-params [params (or/c #f hash?) #f]
                         [#:warm-start warm-start (or/c #f gmm-hmm-result?) #f]
                         [#:n-components n-components exact-positive-integer? 1]
                         [#:n-mix n-mix exact-positive-integer? 1]
                         [#:covariance-type covariance-type (or/c 'diag 'full) 'diag]
                         [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-2]
                         [#:reg-covar reg-covar (and/c (>=/c 0) (</c +inf.0)) 1e-6]
                         [#:n-iter n-iter exact-nonnegative-integer? 10]
                         [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[gmm-hmm-fit], as @racket[gaussian-hmm-params] makes those of
@racket[gaussian-hmm-fit].

@examples[#:eval ev #:label #f
(hash-ref (gmm-hmm-params #:warm-start mixed) 'n-mix)
]}

@defstruct*[gmm-hmm-result
            ([startprob host-vector?]
             [transmat host-matrix?]
             [weights host-matrix?]
             [means (listof host-matrix?)]
             [covariances (listof (or/c host-matrix? (listof host-matrix?)))]
             [converged boolean?]
             [n-iter exact-nonnegative-integer?]
             [log-likelihood flonum?])]{

A fit, as in @racket[gaussian-hmm-result]. @racket[weights] has a row for each state, and
@racket[means] and @racket[covariances] a list element. A state's three are the weights, means
and covariances of a @racket[gaussian-mixture-result]. After a fit with @racket[_states],
@racket[n-iter] is the most steps that any state took, and @racket[converged] whether every
state's fit did.

@examples[#:eval ev #:label #f
(match-define (gmm-hmm-result #:weights #:n-iter #:converged) mixed)
(list (host-matrix-rows weights) n-iter converged)
]}

@defproc[(categorical-hmm-fit [X host-vector?]
                              [#:warm-start warm-start (or/c #f categorical-hmm-result?) #f]
                              [#:states states (or/c #f host-vector?) #f]
                              [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f]
                              [#:n-components n-components exact-positive-integer?
                               (if warm-start
                                   (host-vector-length
                                    (categorical-hmm-result-startprob warm-start))
                                   1)]
                              [#:n-features n-features (or/c #f exact-positive-integer?)
                               (if warm-start
                                   (host-matrix-cols
                                    (categorical-hmm-result-emissionprob warm-start))
                                   #f)]
                              [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-2]
                              [#:n-iter n-iter exact-nonnegative-integer? 10]
                              [#:random-state random-state exact-nonnegative-integer? 0]
                              [#:params params (or/c #f hash?) #f])
         categorical-hmm-result?]{

Like @racket[gaussian-hmm-fit], for symbols: @racket[X] is an @racket['int64] host vector of
integers from 0, below @racket[n-features]. If that is @racket[#f], the largest symbol of
@racket[X] is the last.

@examples[#:eval ev #:label #f
(define symbols
  (list->host-vector '(0 0 0 1 0 0 2 2 1 2 2 2 0 0 0 0 2 2 2 1 2 0 0 0)))
(define spoken
  (categorical-hmm-fit symbols #:n-components 2 #:n-iter 100 #:tol 1e-6))
(host-matrix->list* (categorical-hmm-result-emissionprob spoken))
]

The probabilities of the symbols start at random. The first steps from there can gain so
little that the default @racket[tol] ends the fit, as it does here.

After a step, or a fit with @racket[states], a symbol of the model that @racket[X] lacks has
probability 0 in every state that some row can be in. A state that no row can be in gets equal
probabilities for all symbols. A later sequence with the symbol is then impossible, unless
such a state can give it.}

@defproc[(categorical-hmm-params [params (or/c #f hash?) #f]
                                 [#:warm-start warm-start (or/c #f categorical-hmm-result?) #f]
                                 [#:n-components n-components exact-positive-integer? 1]
                                 [#:n-features n-features (or/c #f exact-positive-integer?) #f]
                                 [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-2]
                                 [#:n-iter n-iter exact-nonnegative-integer? 10]
                                 [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[categorical-hmm-fit], as @racket[gaussian-hmm-params] makes those
of @racket[gaussian-hmm-fit].

@examples[#:eval ev #:label #f
(hash-ref (categorical-hmm-params #:warm-start spoken) 'n-features)
]}

@defstruct*[categorical-hmm-result
            ([startprob host-vector?]
             [transmat host-matrix?]
             [emissionprob host-matrix?]
             [converged boolean?]
             [n-iter exact-nonnegative-integer?]
             [log-likelihood flonum?])]{

A fit, as in @racket[gaussian-hmm-result]. @racket[emissionprob] has a row for each state,
with the probability of each symbol.

A result made by hand is a model to use, or a start for a fit:

@examples[#:eval ev #:label #f
(define dice
  (categorical-hmm-result (list->host-vector '(0.5 0.5))
                          (list*->host-matrix '((0.8 0.2) (0.2 0.8)))
                          (list*->host-matrix '((0.9 0.1) (0.2 0.8)))
                          #f
                          0
                          -inf.0))
(define throws (list->host-vector '(0 0 0 0 1 1 1 0 0 0 1 1 1 1)))
(hmm-score dice throws)
]}

@defproc[(hmm-result? [v any/c]) boolean?]{

Whether @racket[v] is a result of one of these fits. The procedures below take any.

@examples[#:eval ev #:label #f
(map hmm-result? (list moves dice symbols))
]}

@defproc[(hmm-predict [result hmm-result?]
                      [X (or/c host-matrix? host-vector?)]
                      [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f])
         host-vector?]{

The states of the likeliest path through @racket[X], from 0. A sequence that the model cannot
give is refused, here and by the next two.

@examples[#:eval ev #:label #f
(hmm-predict moves steps)
(eval:error (hmm-predict dice (list->host-vector '(0 2))))
]}

@defproc[(hmm-predict-proba [result hmm-result?]
                            [X (or/c host-matrix? host-vector?)]
                            [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f])
         host-matrix?]{

The probability of each state at each row, given the whole sequence: a row per row of
@racket[X] and a column per state. The likeliest state of a row is not always the one on the
likeliest path.

@examples[#:eval ev #:label #f
(hmm-predict-proba moves (list*->host-matrix '((2) (5.6) (9))))
]}

@defproc[(hmm-decode [result hmm-result?]
                     [X (or/c host-matrix? host-vector?)]
                     [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f])
         (values flonum? host-vector?)]{

The likeliest path as @racket[hmm-predict] gives it, after the logarithm of its probability
together with @racket[X].

@examples[#:eval ev #:label #f
(hmm-decode dice throws)
]}

@defproc[(hmm-score [result hmm-result?]
                    [X (or/c host-matrix? host-vector?)]
                    [#:lengths lengths (or/c #f (listof exact-positive-integer?)) #f])
         flonum?]{

The logarithm of the probability, or of the density, of @racket[X]; the sum over its sequences.
It is @racket[-inf.0] for a sequence the model cannot give.

@examples[#:eval ev #:label #f
(hmm-score moves steps)
(hmm-score moves steps #:lengths '(6 4))
]}

@defproc[(hmm-sample [result hmm-result?]
                     [n-samples exact-positive-integer? 1]
                     [#:random-state random-state exact-nonnegative-integer? 0])
         (values (or/c host-matrix? host-vector?) host-vector?)]{

One sequence drawn from the model, and the state of each of its rows.

@examples[#:eval ev #:label #f
(hmm-sample dice 5)
]}

@(close-eval ev)
