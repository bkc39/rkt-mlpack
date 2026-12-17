#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base))

@title[#:tag "decomposition"]{Decomposition}

@defmodule[mlpack/decomposition #:no-declare]
@declare-exporting[mlpack/decomposition mlpack]

@(define ev (make-mlpack-eval))

A decomposition describes each sample by a few numbers, its @deftech{scores},
one for each of a few @deftech{components}. Components that account for equally
much can be any that span the same space, and another number of threads can find
others.

@section[#:tag "pca"]{Principal component analysis}

The components are the directions in which the samples vary most, at right angles
to each other.

@defproc[(pca-fit [X host-matrix?]
                  [#:n-components n-components
                   (or/c #f exact-positive-integer? (and/c flonum? (>/c 0) (</c 1)))
                   #f]
                  [#:params params (or/c #f hash?) #f])
         pca-result?]{

The first @racket[n-components] @tech{components} of @racket[X], which needs two
different rows. There are as many as @racket[X] has rows or columns, whichever is
less, and @racket[#f] keeps them all. A float between 0 and 1 keeps as many as it
takes to explain more than that share of the variance.

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((1 2 0) (3 5 1) (6 7 0) (8 11 2))))
(define fit (pca-fit X #:n-components 2))
(pca-result-components fit)
(pca-result-explained-variance-ratio fit)
(eval:error (pca-fit X #:n-components 4))
]

A column counts by its variance, so scale columns that are not comparable, as
with @racket[standard-scaler-fit]. With more columns than rows, the fit needs
room for a number per pair of columns, and time to match;
@racket[tsvd-fit] on centred rows does not.}

@defproc[(pca-transform [result pca-result?] [X host-matrix?]) host-matrix?]{

The @tech{scores} of the rows of @racket[X], one column per component.

@examples[#:eval ev #:label #f
(pca-transform fit X)
(pca-transform fit (list*->host-matrix '((5 6 1))))
]}

@defproc[(pca-inverse-transform [result pca-result?] [X host-matrix?]) host-matrix?]{

The rows whose @tech{scores} are @racket[X]. With fewer components than
columns, they are as close to the originals as the components allow.

@examples[#:eval ev #:label #f
(define one (pca-fit X #:n-components 1))
(pca-inverse-transform one (pca-transform one X))
]}

@defproc[(pca-fit-transform [X host-matrix?]
                            [#:n-components n-components
                             (or/c #f exact-positive-integer? (and/c flonum? (>/c 0) (</c 1)))
                             #f]
                            [#:params params (or/c #f hash?) #f])
         (values pca-result? host-matrix?)]{

The fit of @racket[X] and the @tech{scores} of its rows.

@examples[#:eval ev #:label #f
(define-values (most scores) (pca-fit-transform X #:n-components 0.9))
scores
]}

@defproc[(pca-params [params (or/c #f hash?) #f]
                     [#:n-components n-components
                      (or/c #f exact-positive-integer? (and/c flonum? (>/c 0) (</c 1)))
                      #f])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(pca-params #:n-components 2)
]}

@defstruct*[pca-result ([components host-matrix?]
                        [explained-variance host-vector?]
                        [explained-variance-ratio host-vector?]
                        [singular-values host-vector?]
                        [mean host-vector?]
                        [noise-variance flonum?])]{

A fit: a unit vector per row of @racket[components], whose entry of largest
magnitude is positive; the variance along each, in decreasing order, and its
share of the total; the singular values of @racket[X] less the @racket[mean] of
its rows; and the mean of the variances that were not kept, or 0.}

@section[#:tag "tsvd"]{Truncated singular value decomposition}

The components are the directions that account for most of the samples' squared
lengths, at right angles to each other. Unlike those of @racket[pca-fit], they
are directions from the origin and not from the mean.

@defproc[(tsvd-fit [X host-matrix?]
                   [#:n-components n-components exact-positive-integer? 2]
                   [#:n-iter n-iter exact-nonnegative-integer? 5]
                   [#:n-oversamples n-oversamples exact-nonnegative-integer? 10]
                   [#:random-state random-state exact-nonnegative-integer? 0]
                   [#:params params (or/c #f hash?) #f])
         tsvd-result?]{

The first @racket[n-components] @tech{components} of @racket[X], at most as many
as it has rows or columns.

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((5 4 0) (4 5 1) (1 0 3) (0 2 5))))
(define fit (tsvd-fit X))
(tsvd-result-components fit)
(tsvd-result-singular-values fit)
]

The fit starts from @racket[n-components] and @racket[n-oversamples] random
directions and improves them @racket[n-iter] times, so it costs little when few
components are wanted from many columns. It comes closer with more of either, and
is exact when the two counts add up to the rows or columns of @racket[X].

The components of centred rows are the principal ones:

@examples[#:eval ev #:label #f
(define-values (_ centred) (standard-scaler-fit-transform X #:with-std #f))
(tsvd-result-components (tsvd-fit centred))
(pca-result-components (pca-fit X #:n-components 2))
]}

@defproc[(tsvd-transform [result tsvd-result?] [X host-matrix?]) host-matrix?]{

The @tech{scores} of the rows of @racket[X], one column per component.

@examples[#:eval ev #:label #f
(tsvd-transform fit X)
]}

@defproc[(tsvd-inverse-transform [result tsvd-result?] [X host-matrix?]) host-matrix?]{

The rows whose @tech{scores} are @racket[X]. With fewer components than columns,
they are as close to the originals as the components allow.

@examples[#:eval ev #:label #f
(tsvd-inverse-transform fit (tsvd-transform fit X))
]}

@defproc[(tsvd-fit-transform [X host-matrix?]
                             [#:n-components n-components exact-positive-integer? 2]
                             [#:n-iter n-iter exact-nonnegative-integer? 5]
                             [#:n-oversamples n-oversamples exact-nonnegative-integer? 10]
                             [#:random-state random-state exact-nonnegative-integer? 0]
                             [#:params params (or/c #f hash?) #f])
         (values tsvd-result? host-matrix?)]{

The fit of @racket[X] and the @tech{scores} of its rows.

@examples[#:eval ev #:label #f
(define-values (one scores) (tsvd-fit-transform X #:n-components 1))
scores
]}

@defproc[(tsvd-params [params (or/c #f hash?) #f]
                      [#:n-components n-components exact-positive-integer? 2]
                      [#:n-iter n-iter exact-nonnegative-integer? 5]
                      [#:n-oversamples n-oversamples exact-nonnegative-integer? 10]
                      [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(hash-ref (tsvd-params #:n-components 1) 'n-iter)
]}

@defstruct*[tsvd-result ([components host-matrix?]
                         [explained-variance host-vector?]
                         [explained-variance-ratio host-vector?]
                         [singular-values host-vector?])]{

A fit: a unit vector per row of @racket[components], whose entry of largest
magnitude is positive; the variance of each column of @tech{scores} over the
number of rows, and its share of the variance of @racket[X]; and the singular
values, in decreasing order.}

@section[#:tag "nmf"]{Non-negative matrix factorization}

Each sample is a sum of the components in different amounts. Neither the
components nor the amounts are ever negative, so the components are often parts
that can be named: a topic, or a stroke of a digit. The samples cannot be
negative either.

@defproc[(nmf-fit [X host-matrix?]
                  [#:n-components n-components (or/c #f exact-positive-integer?) #f]
                  [#:init init (or/c 'random (list/c host-matrix? host-matrix?)) 'random]
                  [#:solver solver (or/c 'mu 'als) 'mu]
                  [#:beta-loss beta-loss (or/c 'frobenius 'kullback-leibler) 'frobenius]
                  [#:tol tol (>=/c 0) 1e-4]
                  [#:max-iter max-iter exact-nonnegative-integer? 200]
                  [#:random-state random-state exact-nonnegative-integer? 0]
                  [#:params params (or/c #f hash?) #f])
         nmf-result?]{

@racket[n-components] @tech{components} of @racket[X], at most as many as it has
rows or columns, whichever is more. There is one per column for @racket[#f].

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((1 2 0) (2 4 0) (0 1 3) (1 3 3) (0 2 6))))
(define fit (nmf-fit X #:n-components 2 #:max-iter 2000 #:tol 0))
(nmf-result-components fit)
(nmf-result-reconstruction-err fit)
(eval:error (nmf-fit (list*->host-matrix '((1 2) (3 -4)))))
]

The fit starts from random numbers and improves them @racket[max-iter] times, or
until ten more take less than the share @racket[tol] of the first error off the
error. Different starts can end in different components, so compare
@racket[nmf-result-reconstruction-err] over a few values of
@racket[random-state]. To start elsewhere, or to go on from an earlier fit, pass
the list of @tech{scores} and components as @racket[init].

The solver @racket['mu] multiplies by factors that never make the fit worse. It
minimizes the squared differences from @racket[X], or with
@racket['kullback-leibler] the divergence that suits counts. The solver
@racket['als] solves for each matrix in turn and sets what is negative to 0. It
often needs fewer iterations, but it can get worse from one to the next, and it
minimizes squared differences only.}

@defproc[(nmf-fit-transform [X host-matrix?]
                            [#:n-components n-components (or/c #f exact-positive-integer?) #f]
                            [#:init init (or/c 'random (list/c host-matrix? host-matrix?)) 'random]
                            [#:solver solver (or/c 'mu 'als) 'mu]
                            [#:beta-loss beta-loss (or/c 'frobenius 'kullback-leibler) 'frobenius]
                            [#:tol tol (>=/c 0) 1e-4]
                            [#:max-iter max-iter exact-nonnegative-integer? 200]
                            [#:random-state random-state exact-nonnegative-integer? 0]
                            [#:params params (or/c #f hash?) #f])
         (values nmf-result? host-matrix?)]{

The fit of @racket[X] and the @tech{scores} of its rows: the amount of each
component in each. There is no @racketidfont{nmf-transform} for other rows.

@examples[#:eval ev #:label #f
(define-values (parts amounts) (nmf-fit-transform X #:n-components 2 #:max-iter 2000 #:tol 0))
amounts
]}

@defproc[(nmf-inverse-transform [result nmf-result?] [X host-matrix?]) host-matrix?]{

The rows whose @tech{scores} are @racket[X].

@examples[#:eval ev #:label #f
(nmf-inverse-transform parts amounts)
]}

@defproc[(nmf-params [params (or/c #f hash?) #f]
                     [#:n-components n-components (or/c #f exact-positive-integer?) #f]
                     [#:init init (or/c 'random (list/c host-matrix? host-matrix?)) 'random]
                     [#:solver solver (or/c 'mu 'als) 'mu]
                     [#:beta-loss beta-loss (or/c 'frobenius 'kullback-leibler) 'frobenius]
                     [#:tol tol (>=/c 0) 1e-4]
                     [#:max-iter max-iter exact-nonnegative-integer? 200]
                     [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(hash-ref (nmf-params #:n-components 2) 'solver)
]}

@defstruct*[nmf-result ([components host-matrix?]
                        [reconstruction-err flonum?]
                        [n-iter exact-nonnegative-integer?])]{

A fit: a row per component; how far the restored rows are from @racket[X], as the
square root of the sum of the squared differences or of twice the divergence; and
the number of iterations.}

@(close-eval ev)
