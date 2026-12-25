#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "preprocessing"]{Preprocessing}

@defmodule[mlpack/preprocessing #:no-declare]
@declare-exporting[mlpack/preprocessing mlpack]

@(define ev (make-mlpack-eval))

A scaler brings the columns of a matrix to comparable sizes. Its fit learns one
shift and one factor per column, and its transform applies them to any rows, such
as those to predict.

@section[#:tag "standard-scaler"]{Standard scaling}

@defproc[(standard-scaler-fit [X host-matrix?]
                              [#:with-mean with-mean any/c #t]
                              [#:with-std with-std any/c #t]
                              [#:params params (or/c #f hash?) #f])
         standard-scaler-result?]{

The mean of each column of @racket[X], and its standard deviation over the
number of rows.

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((1 100) (3 100) (5 400))))
(define standard (standard-scaler-fit X))
(standard-scaler-result-mean standard)
(standard-scaler-result-scale standard)
]}

@defproc[(standard-scaler-transform [result standard-scaler-result?] [X host-matrix?])
         host-matrix?]{

The rows of @racket[X], less the mean and divided by the scale.

@examples[#:eval ev #:label #f
(standard-scaler-transform standard X)
(standard-scaler-transform standard (list*->host-matrix '((3 200))))
]}

@defproc[(standard-scaler-inverse-transform [result standard-scaler-result?]
                                            [X host-matrix?])
         host-matrix?]{

The rows whose transform is @racket[X].

@examples[#:eval ev #:label #f
(standard-scaler-inverse-transform standard (list*->host-matrix '((0 0) (1 1))))
]}

@defproc[(standard-scaler-fit-transform [X host-matrix?]
                                        [#:with-mean with-mean any/c #t]
                                        [#:with-std with-std any/c #t]
                                        [#:params params (or/c #f hash?) #f])
         (values standard-scaler-result? host-matrix?)]{

The fit of @racket[X] and its transform of @racket[X].

@examples[#:eval ev #:label #f
(define-values (centred centred-X) (standard-scaler-fit-transform X #:with-std #f))
centred-X
]}

@defproc[(standard-scaler-params [params (or/c #f hash?) #f]
                                 [#:with-mean with-mean any/c #t]
                                 [#:with-std with-std any/c #t])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(standard-scaler-params #:with-mean #f)
]}

@defstruct*[standard-scaler-result ([mean host-vector?]
                                    [scale (or/c #f host-vector?)]
                                    [with-mean boolean?])]{

A fit, with an element per column. @racket[scale] is @racket[#f] without
@racket[#:with-std], and 1 for a column whose values are all equal. Values that
differ only by rounding are not equal, and scaling makes their differences as
large as any column's.

It matches by position, or @seclink["matching-results"]{by keyword}, as this chapter's
other results do.

@examples[#:eval ev #:label #f
(match-define (standard-scaler-result #:mean) standard)
mean
]}

@section[#:tag "min-max-scaler"]{Scaling to a range}

@defproc[(min-max-scaler-fit [X host-matrix?]
                             [#:feature-range feature-range (list/c real? real?) '(0 1)]
                             [#:params params (or/c #f hash?) #f])
         min-max-scaler-result?]{

The scaling that moves the least value of each column of @racket[X] to the first
end of @racket[feature-range] and the greatest to the second. The ends are finite,
the lower one first. A column whose values are all equal moves to the first.

@examples[#:eval ev #:label #f
(define min-max (min-max-scaler-fit X))
(min-max-scaler-result-data-min min-max)
(min-max-scaler-result-data-max min-max)
]}

@defproc[(min-max-scaler-transform [result min-max-scaler-result?] [X host-matrix?])
         host-matrix?]{

The rows of @racket[X] scaled. Values outside those of the fit land outside the
range.

@examples[#:eval ev #:label #f
(min-max-scaler-transform min-max X)
(min-max-scaler-transform min-max (list*->host-matrix '((7 250))))
]}

@defproc[(min-max-scaler-inverse-transform [result min-max-scaler-result?]
                                           [X host-matrix?])
         host-matrix?]{

The rows whose transform is @racket[X].

@examples[#:eval ev #:label #f
(min-max-scaler-inverse-transform min-max (list*->host-matrix '((0 0) (1/2 1))))
]}

@defproc[(min-max-scaler-fit-transform [X host-matrix?]
                                       [#:feature-range feature-range
                                        (list/c real? real?) '(0 1)]
                                       [#:params params (or/c #f hash?) #f])
         (values min-max-scaler-result? host-matrix?)]{

The fit of @racket[X] and its transform of @racket[X].

@examples[#:eval ev #:label #f
(define-values (wide wide-X) (min-max-scaler-fit-transform X #:feature-range '(-1 1)))
wide-X
]}

@defproc[(min-max-scaler-params [params (or/c #f hash?) #f]
                                [#:feature-range feature-range
                                 (list/c real? real?) '(0 1)])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(min-max-scaler-params #:feature-range '(-1 1))
]}

@defstruct*[min-max-scaler-result ([data-min host-vector?]
                                   [data-max host-vector?]
                                   [scale host-vector?]
                                   [min host-vector?])]{

A fit, with an element per column: the least and greatest values, and the
@racket[scale] to multiply by before adding @racket[min].}

@section[#:tag "max-abs-scaler"]{Scaling by the largest magnitude}

@defproc[(max-abs-scaler-fit [X host-matrix?]) max-abs-scaler-result?]{

The largest magnitude in each column of @racket[X]. Dividing by it brings the
column within -1 and 1 and keeps its zeros.

@examples[#:eval ev #:label #f
(define Y (list*->host-matrix '((-4 0) (2 10) (0 5))))
(define max-abs (max-abs-scaler-fit Y))
(max-abs-scaler-result-scale max-abs)
]}

@defproc[(max-abs-scaler-transform [result max-abs-scaler-result?] [X host-matrix?])
         host-matrix?]{

The rows of @racket[X] divided by the scale.

@examples[#:eval ev #:label #f
(max-abs-scaler-transform max-abs Y)
]}

@defproc[(max-abs-scaler-inverse-transform [result max-abs-scaler-result?]
                                           [X host-matrix?])
         host-matrix?]{

The rows whose transform is @racket[X].

@examples[#:eval ev #:label #f
(max-abs-scaler-inverse-transform max-abs (list*->host-matrix '((1 1))))
]}

@defproc[(max-abs-scaler-fit-transform [X host-matrix?])
         (values max-abs-scaler-result? host-matrix?)]{

The fit of @racket[X] and its transform of @racket[X].

@examples[#:eval ev #:label #f
(define-values (fit scaled) (max-abs-scaler-fit-transform Y))
scaled
]}

@defstruct*[max-abs-scaler-result ([scale host-vector?])]{

A fit, with an element per column. The scale of a column of zeros is 1.}

@(close-eval ev)
