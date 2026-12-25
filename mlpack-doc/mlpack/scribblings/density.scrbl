#lang scribble/manual
@(require scribble/example
          "defpattern.rkt"
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "density"]{Density estimation}

@defmodule[mlpack/density #:no-declare]
@declare-exporting[mlpack/density mlpack]

@(define ev (make-mlpack-eval))

@defproc[(kernel-density-fit [X host-matrix?]
                             [#:bandwidth bandwidth
                              (or/c (and/c (>/c 0) (</c +inf.0)) 'scott 'silverman)
                              1.0]
                             [#:kernel kernel
                              (or/c 'gaussian 'tophat 'epanechnikov 'exponential 'linear)
                              'gaussian]
                             [#:rtol rtol (real-in 0 1) 0]
                             [#:params params (or/c #f hash?) #f])
         kernel-density-result?]{

Keeps the rows of @racket[X], to estimate how dense samples like them are at any
point. The density there is the average of a @racket[kernel] around each row. With
@italic{u} for the distance to a row, divided by the @racket[bandwidth], the kernels
are, up to a factor that makes their integral 1:
@itemlist[
 @item{@racket['gaussian], @racket[(exp (* -1/2 u u))];}
 @item{@racket['exponential], @racket[(exp (- u))];}
 @item{@racket['tophat], 1 where @italic{u} is less than 1, and 0 elsewhere;}
 @item{@racket['epanechnikov], @racket[(- 1 (* u u))] where that is more than 0;}
 @item{@racket['linear], @racket[(- 1 u)] where that is more than 0.}]

With @italic{n} rows and @italic{d} columns, the @racket[bandwidth]
@racket['scott] is @racket[(expt n (/ -1 (+ d 4)))], and @racket['silverman] is
@racket[(expt (* n (+ d 2) 1/4) (/ -1 (+ d 4)))]. Both suit columns with a
deviation of about 1, as @racket[standard-scaler-fit] makes them.

Densities are exact with an @racket[rtol] of 0. Otherwise each may be off by that
share of itself. With a small @racket[bandwidth] and the kernels @racket['gaussian] or
@racket['exponential], an @racket[rtol] of 0.01 can make
@racket[kernel-density-score-samples] ten times faster.

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((1.0) (1.5) (2.0) (6.0))))
(define fitted (kernel-density-fit X #:bandwidth 0.5))
]}

@defproc[(kernel-density-params [params (or/c #f hash?) #f]
                                [#:bandwidth bandwidth
                                 (or/c (and/c (>/c 0) (</c +inf.0)) 'scott 'silverman)
                                 1.0]
                                [#:kernel kernel
                                 (or/c 'gaussian 'tophat 'epanechnikov 'exponential 'linear)
                                 'gaussian]
                                [#:rtol rtol (real-in 0 1) 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[kernel-density-fit], as @racket[kmeans-params] makes
those of @racket[kmeans-fit].}

@deftogether[(@defpattern[kernel-density-result #:n-samples-fit #:n-features-in #:bandwidth]
              @defproc[(kernel-density-result? [v any/c]) boolean?]
              @defproc[(kernel-density-result-n-samples-fit [result kernel-density-result?])
                       exact-positive-integer?]
              @defproc[(kernel-density-result-n-features-in [result kernel-density-result?])
                       exact-positive-integer?]
              @defproc[(kernel-density-result-bandwidth [result kernel-density-result?])
                       flonum?])]{

A fit, the number of its rows and of their columns, and its bandwidth.

Its name is a pattern that takes these values
@seclink["matching-results"]{by keyword}.

@examples[#:eval ev #:label #f
(match-define (kernel-density-result #:bandwidth h #:n-samples-fit n) fitted)
(list h n)
]}

@defproc[(kernel-density-score-samples [result kernel-density-result?] [X host-matrix?])
         host-vector?]{

The natural logarithm of the density at each row of @racket[X]. It is
@racket[-inf.0] where the density is 0, as it is far from every fitted row with the
kernels @racket['tophat], @racket['epanechnikov] and @racket['linear].

@examples[#:eval ev #:label #f
(kernel-density-score-samples fitted (list*->host-matrix '((1.5) (4.0) (6.0))))
]}

@defproc[(kernel-density-score [result kernel-density-result?] [X host-matrix?]) flonum?]{

The sum of @racket[kernel-density-score-samples], which is the logarithm of the
likelihood of @racket[X].

@examples[#:eval ev #:label #f
(kernel-density-score fitted (list*->host-matrix '((1.5) (4.0) (6.0))))
]}

@(close-eval ev)
