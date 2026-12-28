#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     mlpack/extras
                     racket/base
                     racket/contract/base))

@title[#:tag "extras"]{Written in Racket}

@defmodule[mlpack/extras]

What this library adds to mlpack, in Racket alone. @racketmodname[mlpack] does not provide
it, so require it too. Its package, @tt{mlpack-extras}, comes with @tt{mlpack}.

@(define ev (make-mlpack-eval '(require mlpack/extras)))

@defproc[(gaussian-nb-partial-fit [result (or/c #f gaussian-nb-result?)]
                                  [X host-matrix?]
                                  [y (or/c host-vector?
                                           (listof exact-integer?)
                                           (listof string?)
                                           (listof symbol?))]
                                  [#:sample-weight sample-weight (or/c #f host-vector?) #f]
                                  [#:priors priors (or/c #f host-vector?) @#,elem{@racket[result]'s}]
                                  [#:var-smoothing var-smoothing (and/c (>=/c 0) (</c +inf.0))
                                   @#,elem{@racket[result]'s}])
         gaussian-nb-result?]{

Adds the rows of @racket[X], whose classes are @racket[y], to @racket[result], a fit of
earlier rows. With @racket[#f] the rows are the first. The answer is the fit that
@racket[gaussian-nb-fit] makes of all the rows so far, but for rounding, and
@racket[result] stays as it was. Only @racket[X] has to be in memory:

@examples[#:eval ev #:label #f
(define monday
  (gaussian-nb-partial-fit #f
                           (list*->host-matrix '((1) (2) (3) (9)))
                           '(calm calm calm windy)))
(define tuesday (gaussian-nb-partial-fit monday (list*->host-matrix '((7))) '(windy)))
(host-matrix->list* (gaussian-nb-result-theta tuesday))
(gaussian-nb-predict tuesday (list*->host-matrix '((4) (5))))
]

A class can appear in any batch, and takes its place among the others:

@examples[#:eval ev #:label #f
(define wednesday
  (gaussian-nb-partial-fit tuesday (list*->host-matrix '((30) (34))) '(storm storm)))
(gaussian-nb-result-classes wednesday)
]

A row counts @racket[sample-weight] times, which need not be a whole number, and
@racket[gaussian-nb-result-class-count] then holds sums of weights:

@examples[#:eval ev #:label #f
(host-vector->list
 (gaussian-nb-result-class-count
  (gaussian-nb-partial-fit #f
                           (list*->host-matrix '((1) (3) (9)))
                           '(calm calm windy)
                           #:sample-weight (list->host-vector '(2 1 0.5)))))
]

The first batch takes @racket[priors] and @racket[var-smoothing] as
@racket[gaussian-nb-fit] does, and the later ones keep them unless they are given again.
Given @racket[priors] need one for each class so far. As in a fit of the same rows, a
variance that is still 0 is refused, so the first batch needs rows that differ:

@examples[#:eval ev #:label #f
(eval:error (gaussian-nb-partial-fit #f (list*->host-matrix '((1))) '(calm)))
]

scikit-learn's @tt{partial_fit} differs in four ways:

@itemlist[
 @item{It needs a @tt{classes} argument with the first batch.}
 @item{Its @tt{epsilon_} comes from the last batch alone, and is 0 after a batch of one
       row. @racket[gaussian-nb-result-epsilon] comes from all the rows so far.}
 @item{Its @tt{epsilon_} leaves out the weights. Here a weight of 2 counts as two rows.}
 @item{It takes a first batch without variance.}]

The variances agree with exact arithmetic to about 14 digits, however far from 0 a
column's values are, in whatever order the rows arrive and however small the batches are.
The largest relative error over ten streams of 20,000 rows, one at a time, those in order
evenly spaced:

@tabular[#:style 'boxed #:sep @hspace[2] #:row-properties '(bottom-border ())
 (list (list "Mean, in deviations" "In random order" "In order")
       (list "1e6" "1.2e-14" "5.3e-16")
       (list "1.7e9" "8.9e-15" "2.3e-16"))]

A stream that starts from a @racket[gaussian-nb-fit] keeps the rounding of that fit's
means. After 1,000 rows in one fit and 1,000 one at a time, the largest error was 5.4e-10
at a mean of 1e6 deviations and 9.0e-7 at 1.7e9. Starting with @racket[#f] avoids it.}

@(close-eval ev)
