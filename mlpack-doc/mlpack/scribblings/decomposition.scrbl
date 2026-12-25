#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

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
its rows; and the mean of the variances that were not kept, or 0.

It matches by position, or @seclink["matching-results"]{by keyword}, as this chapter's
other results do.

@examples[#:eval ev #:label #f
(match-define (pca-result #:explained-variance-ratio) fit)
explained-variance-ratio
]}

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

@section[#:tag "kernel-pca"]{Kernel principal component analysis}

These are the principal components of the samples in another space, where a
curved arrangement can become a straight one. The space is given by its
@deftech{kernel}, the inner product there of two samples @italic{x} and
@italic{y}:

@tabular[#:style 'boxed #:sep @hspace[2] #:row-properties '(bottom-border ())
(list (list @bold{Kernel} @bold{Inner product})
      (list @racket['linear] @elem{@italic{x} · @italic{y}})
      (list @racket['poly]
            @elem{(@racket[gamma] @italic{x} · @italic{y} + @racket[coef0])@superscript{@racket[degree]}})
      (list @racket['rbf] @elem{exp(−@racket[gamma] |@italic{x} − @italic{y}|@superscript{2})})
      (list @racket['sigmoid] @elem{tanh(@racket[gamma] @italic{x} · @italic{y} + @racket[coef0])})
      (list @racket['cosine] @elem{@italic{x} · @italic{y} / (|@italic{x}| |@italic{y}|)}))]

A @racket[gamma] of @racket[#f] is 1 over the number of columns.

@defproc[(kernel-pca-fit [X host-matrix?]
                         [#:n-components n-components (or/c #f exact-positive-integer?) #f]
                         [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine) 'linear]
                         [#:gamma gamma (or/c #f (>/c 0)) #f]
                         [#:degree degree exact-positive-integer? 3]
                         [#:coef0 coef0 real? 1]
                         [#:params params (or/c #f hash?) #f])
         kernel-pca-result?]{

The first @racket[n-components] principal components of @racket[X] under
@racket[kernel], at most one per row. With @racket[#f], there are as many as vary
beyond rounding.

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((0 1) (1 0) (0 -1) (-1 0) (0 4) (4 0) (0 -5) (-5 0))))
(define fit (kernel-pca-fit X #:kernel 'rbf #:n-components 2))
(kernel-pca-result-eigenvalues fit)
]

The fit needs room for three numbers per pair of rows and time that grows with the
cube of the rows, so for more than a few thousand use @racket[nystroem-fit] and
then @racket[pca-fit].}

@defproc[(kernel-pca-fit-transform [X host-matrix?]
                                   [#:n-components n-components (or/c #f exact-positive-integer?) #f]
                                   [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine) 'linear]
                                   [#:gamma gamma (or/c #f (>/c 0)) #f]
                                   [#:degree degree exact-positive-integer? 3]
                                   [#:coef0 coef0 real? 1]
                                   [#:params params (or/c #f hash?) #f])
         (values kernel-pca-result? host-matrix?)]{

The fit of @racket[X] and the @tech{scores} of its rows. There is no
@racketidfont{kernel-pca-transform} for other rows.

@examples[#:eval ev #:label #f
(define-values (_ scores) (kernel-pca-fit-transform X #:kernel 'rbf #:n-components 1))
scores
]

The first component sets the inner four points apart from the outer four, which no
straight line does.}

@defproc[(kernel-pca-params [params (or/c #f hash?) #f]
                            [#:n-components n-components (or/c #f exact-positive-integer?) #f]
                            [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine) 'linear]
                            [#:gamma gamma (or/c #f (>/c 0)) #f]
                            [#:degree degree exact-positive-integer? 3]
                            [#:coef0 coef0 real? 1])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(hash-ref (kernel-pca-params #:kernel 'poly) 'degree)
]}

@defstruct*[kernel-pca-result ([eigenvalues host-vector?] [eigenvectors host-matrix?])]{

A fit: the sum of the squares of each column of @tech{scores}, in decreasing
order, and the columns themselves divided by its square root. The entry of largest
magnitude in each is positive. The @racket['sigmoid] kernel is not always an inner
product. Components with a negative eigenvalue count as ones that do not vary:
their eigenvalue and scores are 0.}

@section[#:tag "nystroem"]{Nystroem features}

The inner products of these features are close to a @tech{kernel}, so a linear
method on them does roughly what the kernel method would. The fit only picks
@racket[n-components] points, which the samples are then compared with. Both take
time in proportion to the rows.

@defproc[(nystroem-fit [X host-matrix?]
                       [#:n-components n-components exact-positive-integer? 100]
                       [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine) 'rbf]
                       [#:gamma gamma (or/c #f (>/c 0)) #f]
                       [#:degree degree exact-positive-integer? 3]
                       [#:coef0 coef0 real? 1]
                       [#:selection selection (or/c 'random 'k-means) 'random]
                       [#:random-state random-state exact-nonnegative-integer? 0]
                       [#:params params (or/c #f hash?) #f])
         nystroem-result?]{

Picks @racket[n-components] different rows of @racket[X], or all when it has
fewer. The @racket[selection] @racket['k-means] takes the centres of a few
iterations of k-means instead, which costs more and usually comes closer to the
kernel.

@examples[#:eval ev #:label #f
(define fit (nystroem-fit X #:n-components 3 #:gamma 0.1))
(nystroem-result-components fit)
]}

@defproc[(nystroem-transform [result nystroem-result?] [X host-matrix?]) host-matrix?]{

The features of the rows of @racket[X], one column per component. mlpack turns them
by the singular vectors of the components' kernel, whose signs depend on the linear
algebra library. So the features from two machines can differ while their products
agree: fit whatever uses the features on the machine that makes them.

@examples[#:eval ev #:label #f
(nystroem-transform fit (list*->host-matrix '((0 1) (3 3))))
]}

@defproc[(nystroem-fit-transform [X host-matrix?]
                                 [#:n-components n-components exact-positive-integer? 100]
                                 [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine) 'rbf]
                                 [#:gamma gamma (or/c #f (>/c 0)) #f]
                                 [#:degree degree exact-positive-integer? 3]
                                 [#:coef0 coef0 real? 1]
                                 [#:selection selection (or/c 'random 'k-means) 'random]
                                 [#:random-state random-state exact-nonnegative-integer? 0]
                                 [#:params params (or/c #f hash?) #f])
         (values nystroem-result? host-matrix?)]{

The fit of @racket[X] and the features of its rows. Their principal components are
close to those of @racket[kernel-pca-fit]:

@examples[#:eval ev #:label #f
(define-values (all features) (nystroem-fit-transform X #:n-components 8))
(define components (pca-fit features #:n-components 2))
(for/list ([x (host-vector->list (pca-result-singular-values components))])
  (* x x))
]}

@defproc[(nystroem-params [params (or/c #f hash?) #f]
                          [#:n-components n-components exact-positive-integer? 100]
                          [#:kernel kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine) 'rbf]
                          [#:gamma gamma (or/c #f (>/c 0)) #f]
                          [#:degree degree exact-positive-integer? 3]
                          [#:coef0 coef0 real? 1]
                          [#:selection selection (or/c 'random 'k-means) 'random]
                          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(hash-ref (nystroem-params #:n-components 20) 'kernel)
]}

@defstruct*[nystroem-result ([components host-matrix?]
                             [kernel (or/c 'linear 'poly 'rbf 'sigmoid 'cosine)]
                             [gamma (>/c 0)]
                             [degree exact-positive-integer?]
                             [coef0 real?])]{

A fit: the points that samples are compared with, a row each, and the
@tech{kernel}.}

@(close-eval ev)

@include-section["radical.scrbl"]
