#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "mixture"]{Mixtures and hidden Markov models}

@defmodule[mlpack/mixture #:no-declare]
@declare-exporting[mlpack/mixture mlpack]

@(define ev (make-mlpack-eval))

A Gaussian mixture takes each row to come from one of several normal distributions, its
components, without saying which.

@defproc[(gaussian-mixture-fit [X host-matrix?]
                               [#:warm-start warm-start (or/c #f gaussian-mixture-result?) #f]
                               [#:n-components n-components exact-positive-integer?
                                (if warm-start
                                    (host-matrix-rows (gaussian-mixture-result-means warm-start))
                                    1)]
                               [#:covariance-type covariance-type (or/c 'full 'diag)
                                (if (and warm-start
                                         (host-matrix?
                                          (gaussian-mixture-result-covariances warm-start)))
                                    'diag
                                    'full)]
                               [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-3]
                               [#:reg-covar reg-covar (and/c (>=/c 0) (</c +inf.0)) 1e-6]
                               [#:max-iter max-iter exact-nonnegative-integer? 100]
                               [#:random-state random-state exact-nonnegative-integer? 0]
                               [#:params params (or/c #f hash?) #f])
         gaussian-mixture-result?]{

Finds the weights, means and covariances under which the rows of @racket[X] are likely, by
expectation maximisation. @racket[X] needs 2 rows, and a row for each component.

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((0) (1) (2) (10) (11) (12))))
(define fit (gaussian-mixture-fit X #:n-components 2))
(host-matrix->list* (gaussian-mixture-result-means fit))
]

Each component has a covariance matrix, or with @racket['diag] only a variance for each
column. @racket[reg-covar] is added to every variance. A fit fails when a component still has
no variance in some direction:

@examples[#:eval ev #:label #f
(define repeats (list*->host-matrix '((0) (0) (5))))
(eval:error (gaussian-mixture-fit repeats #:n-components 2 #:reg-covar 0))
]

The fit starts from the clusters of a k-means, whose draws @racket[random-state] seeds. It
stops when the mean log density of the rows changes by at most @racket[tol], or after
@racket[max-iter] steps. So a fit can converge with a @racket[tol] of 0, which
scikit-learn's never does:

@examples[#:eval ev #:label #f
(gaussian-mixture-result-converged (gaussian-mixture-fit X #:n-components 2 #:tol 0))
]

A fit finds a local optimum, so another seed can give a better one: that with the higher
@racket[gaussian-mixture-result-lower-bound]. A seed repeats a fit exactly, on any number of
threads.

With @racket[warm-start] the fit continues from another one instead:

@examples[#:eval ev #:label #f
(define early (gaussian-mixture-fit X #:n-components 2 #:max-iter 1))
(gaussian-mixture-result-converged early)
(gaussian-mixture-result-converged (gaussian-mixture-fit X #:warm-start early))
]

A @racket[warm-start] is refused where a row of @racket[X] is too far from every one of its
components. A component that reaches no row ends with a weight of 0, and its mean and
covariance then mean nothing; scikit-learn's can come back in a later step.

A fit runs on one thread. Ten steps of 10 components on 20,000 rows of 50 columns take 5.6
seconds with @racket['diag], against scikit-learn's 0.36, and 6.5 with @racket['full],
against 3.6. A fit of 100 full components of 500 columns holds 0.9 GB. There are no tied or
spherical covariances, and a fit has one start.}

@defproc[(gaussian-mixture-params [params (or/c #f hash?) #f]
                                  [#:warm-start warm-start (or/c #f gaussian-mixture-result?) #f]
                                  [#:n-components n-components exact-positive-integer? 1]
                                  [#:covariance-type covariance-type (or/c 'full 'diag) 'full]
                                  [#:tol tol (and/c (>=/c 0) (</c +inf.0)) 1e-3]
                                  [#:reg-covar reg-covar (and/c (>=/c 0) (</c +inf.0)) 1e-6]
                                  [#:max-iter max-iter exact-nonnegative-integer? 100]
                                  [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[gaussian-mixture-fit], as @racket[kmeans-params] makes those of
@racket[kmeans-fit]. With a @racket[warm-start], the number and the type of its components
are the defaults. Put the start in the set: one made without it holds an
@racket[n-components] of 1, which is refused beside a @racket[warm-start] of more.

@examples[#:eval ev #:label #f
(hash-ref (gaussian-mixture-params #:warm-start fit) 'n-components)
]}

@defstruct*[gaussian-mixture-result
            ([weights host-vector?]
             [means host-matrix?]
             [covariances (or/c host-matrix? (listof host-matrix?))]
             [converged boolean?]
             [n-iter exact-nonnegative-integer?]
             [lower-bound flonum?])]{

A fit: each component's share of the rows; a mean per row of @racket[means]; a list with a
covariance matrix for each component, or with @racket['diag] one matrix with a row of
variances for each; whether the fit stopped by @racket[_tol]; the steps it took; and the
mean log density of the fitted rows.

@examples[#:eval ev #:label #f
(match-define (gaussian-mixture-result #:weights #:covariances #:n-iter) fit)
(host-vector->list weights)
(map host-matrix->list* covariances)
n-iter
]

A result made by hand is a start for a fit. Its arrays hold @racket['float64], and a
covariance that is not symmetric and positive definite is refused:

@examples[#:eval ev #:label #f
(define start
  (gaussian-mixture-result (list->host-vector '(0.5 0.5))
                           (list*->host-matrix '((0) (12)))
                           (list (list*->host-matrix '((1))) (list*->host-matrix '((1))))
                           #f
                           0
                           -inf.0))
(host-matrix->list*
 (gaussian-mixture-result-means (gaussian-mixture-fit X #:warm-start start)))
]}

@defproc[(gaussian-mixture-predict [result gaussian-mixture-result?] [X host-matrix?])
         host-vector?]{

The most probable component of each row of @racket[X], as its place among
@racket[result]'s, from 0. If components tie, the first wins.

@examples[#:eval ev #:label #f
(gaussian-mixture-predict fit X)
]}

@defproc[(gaussian-mixture-predict-proba [result gaussian-mixture-result?] [X host-matrix?])
         host-matrix?]{

The probability of each component, with a row per row of @racket[X] and a column per
component. A row too far from every component to have probabilities is refused, here and by
@racket[gaussian-mixture-predict]. On one thread, 20,000 rows of 50 columns under 10
components take 56 ms with @racket['diag], against scikit-learn's 29, and 166 with
@racket['full], against 199.

@examples[#:eval ev #:label #f
(gaussian-mixture-predict-proba fit (list*->host-matrix '((1) (5) (7))))
]}

@defproc[(gaussian-mixture-score-samples [result gaussian-mixture-result?] [X host-matrix?])
         host-vector?]{

The natural logarithm of the mixture's density at each row of @racket[X]. A low one marks a
row unlike the fitted ones.

@examples[#:eval ev #:label #f
(gaussian-mixture-score-samples fit (list*->host-matrix '((1) (5) (100))))
]}

@defproc[(gaussian-mixture-sample [result gaussian-mixture-result?]
                                  [n-samples exact-positive-integer? 1]
                                  [#:random-state random-state exact-nonnegative-integer? 0])
         (values host-matrix? host-vector?)]{

Rows drawn from the mixture, and the component of each.

@examples[#:eval ev #:label #f
(gaussian-mixture-sample fit 3)
]}

@(close-eval ev)

@include-section["hmm.scrbl"]
