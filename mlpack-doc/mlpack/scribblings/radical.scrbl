#lang scribble/manual
@(require "evaluator.rkt"
          scribble/example
          (for-label mlpack
                     racket/base
                     racket/contract/base))

@title[#:tag "radical"]{Independent component analysis}

Each column is taken to be a mixture of as many unknown sources as there are
columns, as when two microphones each record two speakers. The components undo
the mixture: their @tech{scores} are the sources. This is mlpack's RADICAL
algorithm, which looks for the scores that tell the least about each other.

@(define ev (make-mlpack-eval))

@defproc[(radical-fit [X host-matrix?]
                      [#:noise-std-dev noise-std-dev (>=/c 0) 0.175]
                      [#:replicates replicates exact-positive-integer? 30]
                      [#:angles angles exact-positive-integer? 150]
                      [#:sweeps sweeps (or/c #f exact-positive-integer?) #f]
                      [#:random-state random-state exact-nonnegative-integer? 0]
                      [#:params params (or/c #f hash?) #f])
         radical-result?]{

As many components as @racket[X] has columns. The columns must be linearly
independent, and none so small beside the others that rounding hides it:
@racket[standard-scaler-fit-transform] brings them to one scale.

@examples[#:eval ev #:label #f
(random-seed 0)
(define X
  (list*->host-matrix (for/list ([_ 1000])
                        (define a (random))
                        (define b (random))
                        (list (+ (* 3 a) b) (- b a)))))
(define fit (radical-fit X))
(radical-result-mixing fit)
]

Each row of @racket[radical-result-mixing] says how much of each source is in a
column of @racket[X]. Here one source goes in 3 to −1, as @racket[a] does, and
the other 1 to 1, as @racket[b] does. Sources come back in any order, with either
sign and with variance 1.

A sweep turns each pair of columns by the best of @racket[angles] angles, judged on
@racket[replicates] copies of the rows with noise of @racket[noise-std-dev] added.
@racket[#f] for @racket[sweeps] makes one fewer than there are columns. With 1,000
rows, each pair takes about a second a sweep, so for more than a few columns
reduce them first with @racket[pca-fit].}

@defproc[(radical-transform [result radical-result?] [X host-matrix?]) host-matrix?]{

The sources of the rows of @racket[X], one column per component.

@examples[#:eval ev #:label #f
(define rows (list*->host-matrix '((0 0) (3 -1) (1 1))))
(radical-transform fit rows)
]}

@defproc[(radical-inverse-transform [result radical-result?] [X host-matrix?]) host-matrix?]{

The rows whose sources are @racket[X].

@examples[#:eval ev #:label #f
(radical-inverse-transform fit (radical-transform fit rows))
]}

@defproc[(radical-fit-transform [X host-matrix?]
                                [#:noise-std-dev noise-std-dev (>=/c 0) 0.175]
                                [#:replicates replicates exact-positive-integer? 30]
                                [#:angles angles exact-positive-integer? 150]
                                [#:sweeps sweeps (or/c #f exact-positive-integer?) #f]
                                [#:random-state random-state exact-nonnegative-integer? 0]
                                [#:params params (or/c #f hash?) #f])
         (values radical-result? host-matrix?)]{

The fit of @racket[X] and the sources of its rows.

@examples[#:eval ev #:label #f
(define-values (_ found) (radical-fit-transform X #:replicates 10))
(host-matrix-ref found 0 0)
]}

@defproc[(radical-params [params (or/c #f hash?) #f]
                         [#:noise-std-dev noise-std-dev (>=/c 0) 0.175]
                         [#:replicates replicates exact-positive-integer? 30]
                         [#:angles angles exact-positive-integer? 150]
                         [#:sweeps sweeps (or/c #f exact-positive-integer?) #f]
                         [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params], as from @racket[kmeans-params].

@examples[#:eval ev #:label #f
(hash-ref (radical-params #:replicates 10) 'angles)
]}

@defstruct*[radical-result ([components host-matrix?]
                            [mixing host-matrix?]
                            [mean host-vector?])]{

A fit: a row per component, whose entry of largest magnitude is positive; the
inverse of those, with a row per column of @racket[X] and a column per source; and
the mean of the rows.}

@(close-eval ev)
