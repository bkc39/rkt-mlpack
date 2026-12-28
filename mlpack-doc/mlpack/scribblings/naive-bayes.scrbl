#lang scribble/manual
@(require scribble/example
          "defpattern.rkt"
          "evaluator.rkt"
          (for-label mlpack
                     mlpack/extras
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "naive-bayes"]{Naive Bayes}

@defmodule[mlpack/naive-bayes #:no-declare]
@declare-exporting[mlpack/naive-bayes mlpack]

@(define ev (make-mlpack-eval))

@defproc[(gaussian-nb-fit [X host-matrix?]
                          [y (or/c host-vector?
                                   (listof exact-integer?)
                                   (listof string?)
                                   (listof symbol?))]
                          [#:priors priors (or/c #f host-vector?) #f]
                          [#:var-smoothing var-smoothing (and/c (>=/c 0) (</c +inf.0)) 1e-9]
                          [#:params params (or/c #f hash?) #f])
         gaussian-nb-result?]{

Finds the mean and the variance of each column of @racket[X] in each class of
@racket[y]. A row's class is then predicted as if its columns were independent and
normally distributed in every class. A host-vector of classes holds @racket['int64].

The @racket[priors] are the classes' probabilities before a row is seen, one for each
class in increasing order, with a sum of 1. By default they are the classes' shares of
the rows. @racket[gaussian-nb-partial-fit] adds rows to a fit.

The largest variance of a column of @racket[X], times @racket[var-smoothing], is added
to every variance. A fit in which a variance is still 0, or too small to divide by,
fails.

@examples[#:eval ev #:label #f
(define winds (list*->host-matrix '((1) (2) (3) (7) (9))))
(define weather (gaussian-nb-fit winds '(calm calm calm windy windy)))
(eval:error (gaussian-nb-fit (list*->host-matrix '((1) (1))) '(calm windy)))
]}

@defproc[(gaussian-nb-params [params (or/c #f hash?) #f]
                             [#:priors priors (or/c #f host-vector?) #f]
                             [#:var-smoothing var-smoothing (and/c (>=/c 0) (</c +inf.0)) 1e-9])
         (hash/c symbol? any/c)]{

The parameters for @racket[gaussian-nb-fit], as @racket[kmeans-params] makes those of
@racket[kmeans-fit].

@examples[#:eval ev #:label #f
(gaussian-nb-params #:var-smoothing 1e-6)
]}

@deftogether[(@defpattern[gaussian-nb-result
                          #:classes #:class-count #:class-prior #:theta #:var #:epsilon
                          #:n-features-in]
              @defproc[(gaussian-nb-result? [v any/c]) boolean?]
              @defproc[(gaussian-nb-result-classes [result gaussian-nb-result?]) list?]
              @defproc[(gaussian-nb-result-class-count [result gaussian-nb-result?])
                       host-vector?]
              @defproc[(gaussian-nb-result-class-prior [result gaussian-nb-result?])
                       host-vector?]
              @defproc[(gaussian-nb-result-theta [result gaussian-nb-result?]) host-matrix?]
              @defproc[(gaussian-nb-result-var [result gaussian-nb-result?]) host-matrix?]
              @defproc[(gaussian-nb-result-epsilon [result gaussian-nb-result?])
                       (and/c flonum? (>=/c 0))]
              @defproc[(gaussian-nb-result-n-features-in [result gaussian-nb-result?])
                       exact-positive-integer?])]{

A fit: its classes in increasing order, the number of rows of each, their priors, their
means @racket[theta] and variances @racket[var], the @racket[epsilon] that was added to
the variances, and the number of columns. @racket[theta] and @racket[var] have a row per
class and a column per column of the fitted rows.

@examples[#:eval ev #:label #f
(match-define (gaussian-nb-result #:classes classes #:theta theta #:var var) weather)
classes
(host-matrix->list* theta)
(host-matrix->list* var)
(host-vector->list (gaussian-nb-result-class-count weather))
(host-vector->list (gaussian-nb-result-class-prior weather))
]}

@defproc[(gaussian-nb-predict [result gaussian-nb-result?] [X host-matrix?])
         (or/c host-vector? list?)]{

The most probable class of each row of @racket[X]. If classes tie, the first in
@racket[gaussian-nb-result-classes] wins. The result is a host-vector if the fit was
given one, and otherwise a list.

A prediction takes time, and memory on each thread, in the square of the columns: 0.6
seconds and 0.4 GB for one row of 5,000.

@examples[#:eval ev #:label #f
(gaussian-nb-predict weather (list*->host-matrix '((4) (5))))
]}

@defproc[(gaussian-nb-predict-proba [result gaussian-nb-result?] [X host-matrix?])
         host-matrix?]{

The probability of each class, with a row per row of @racket[X] and a column per class.
Columns that depend on each other are counted as separate evidence, so the probabilities
tend to be too close to 0 and 1. They cost what @racket[gaussian-nb-predict] does.

@examples[#:eval ev #:label #f
(gaussian-nb-predict-proba weather (list*->host-matrix '((4) (5))))
(define even
  (gaussian-nb-fit winds
                   '(calm calm calm windy windy)
                   #:priors (list->host-vector '(0.5 0.5))))
(gaussian-nb-predict-proba even (list*->host-matrix '((4) (5))))
]

The probabilities of a row far from every class are rounded, and may not add up to 1.
A row so far from every class that none has a probability is refused.}

@(close-eval ev)
