#lang scribble/manual
@(require scribble/example
          "defpattern.rkt"
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "forest"]{Forests of trees}

@declare-exporting[mlpack/tree mlpack]

@(define ev (make-mlpack-eval))

@defproc[(random-forest-classifier-fit
          [X host-matrix?]
          [y (or/c host-vector? (listof exact-integer?) (listof string?) (listof symbol?))]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           'sqrt]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f]
          [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         random-forest-classifier-result?]{

Grows @racket[n-estimators] trees as @racket[decision-tree-classifier-fit] does, each
from its own draw of the rows, to predict the classes @racket[y]. With
@racket[bootstrap], a tree's rows are @racket[max-samples] rows drawn with replacement
from all of them, and a row drawn twice weighs twice; a draw that holds only rows of
weight 0 is drawn again from the others. @racket[max-samples], which needs
@racket[bootstrap], is @racket[#f] for all the rows, a count of at most their number,
or a real for that share of them, rounded half to even and at least 1. Without
@racket[bootstrap], every tree has every row. Each node of each tree tries
@racket[max-features] columns, drawn again for each node.

Tree @italic{t} is seeded by @racket[random-state] and @italic{t}, so a fit is the same
on any number of threads. Trees grow side by side on one thread, and one more for each
100,000 values of @racket[X] counted once per tree, up to the number of trees and
@racket[(current-thread-count)]. Each tree being grown copies the rows it was drawn, so
@italic{k} threads need memory for @italic{k} copies of @racket[X].

@examples[#:eval ev #:label #f
(define fruit (list*->host-matrix '((150 7) (170 8) (140 7) (110 19) (120 18))))
(define grove (random-forest-classifier-fit fruit '(apple apple apple banana banana)))
]}

@defproc[(random-forest-classifier-params
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           'sqrt]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[random-forest-classifier-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[random-forest-classifier-result
                          #:classes #:n-features-in #:feature-importances]
              @defproc[(random-forest-classifier-result? [v any/c]) boolean?]
              @defproc[(random-forest-classifier-result-classes
                        [result random-forest-classifier-result?])
                       list?]
              @defproc[(random-forest-classifier-result-n-features-in
                        [result random-forest-classifier-result?])
                       exact-positive-integer?])]{

A fit, its classes in increasing order, and the number of columns of its rows.

Its name is a pattern that takes these values and the feature importances
@seclink["matching-results"]{by keyword}, as this chapter's other results do.

@examples[#:eval ev #:label #f
(match-define (random-forest-classifier-result #:classes) grove)
classes
]}

@defproc[(random-forest-classifier-predict-proba [result random-forest-classifier-result?]
                                                 [X host-matrix?])
         host-matrix?]{

For each row of @racket[X], the mean over the trees of each class's share in the leaf
the row reaches, added in the order of the trees.

@examples[#:eval ev #:label #f
(random-forest-classifier-predict-proba grove (list*->host-matrix '((135 10))))
]}

@defproc[(random-forest-classifier-predict [result random-forest-classifier-result?]
                                           [X host-matrix?])
         (or/c host-vector? list?)]{

The class of each row of @racket[X] with the largest mean share; of equal shares, the
first in @racket[random-forest-classifier-result-classes]. A host-vector if the fit was
given one, and otherwise a list.

@examples[#:eval ev #:label #f
(random-forest-classifier-predict grove (list*->host-matrix '((160 9) (115 15))))
]}

@defproc[(extra-trees-classifier-fit
          [X host-matrix?]
          [y (or/c host-vector? (listof exact-integer?) (listof string?) (listof symbol?))]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           'sqrt]
          [#:bootstrap bootstrap boolean? #f]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f]
          [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         extra-trees-classifier-result?]{

Grows trees as @racket[random-forest-classifier-fit] does, but each node tries one
threshold per column, drawn uniformly between the least and greatest value of the
column in the node, and keeps the best of the columns it tries. A column whose
threshold leaves fewer than @racket[min-samples-leaf] rows on a side counts as tried.

@examples[#:eval ev #:label #f
(define thicket (extra-trees-classifier-fit fruit '(apple apple apple banana banana)))
(extra-trees-classifier-predict-proba thicket (list*->host-matrix '((135 10))))
]}

@defproc[(extra-trees-classifier-params
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           'sqrt]
          [#:bootstrap bootstrap boolean? #f]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[extra-trees-classifier-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[extra-trees-classifier-result
                          #:classes #:n-features-in #:feature-importances]
              @defproc[(extra-trees-classifier-result? [v any/c]) boolean?]
              @defproc[(extra-trees-classifier-result-classes
                        [result extra-trees-classifier-result?])
                       list?]
              @defproc[(extra-trees-classifier-result-n-features-in
                        [result extra-trees-classifier-result?])
                       exact-positive-integer?]
              @defproc[(extra-trees-classifier-predict-proba
                        [result extra-trees-classifier-result?]
                        [X host-matrix?])
                       host-matrix?]
              @defproc[(extra-trees-classifier-predict
                        [result extra-trees-classifier-result?]
                        [X host-matrix?])
                       (or/c host-vector? list?)])]{

A fit, its classes, the number of columns of its rows, and the mean shares and classes
of rows of @racket[X], as for @racket[random-forest-classifier-fit].}

@defproc[(random-forest-regressor-fit
          [X host-matrix?]
          [y host-vector?]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           1.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f]
          [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         random-forest-regressor-result?]{

Grows trees as @racket[decision-tree-regressor-fit] does, each from its own draw of the
rows, as @racket[random-forest-classifier-fit] draws them. Each node tries every column
by default, as in scikit-learn.

@examples[#:eval ev #:label #f
(define days (list*->host-matrix '((1) (2) (3) (10))))
(define warmth (random-forest-regressor-fit days (list->host-vector '(14 16 21 5))))
(random-forest-regressor-predict warmth (list*->host-matrix '((2.8) (9))))
]}

@defproc[(random-forest-regressor-params
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           1.0]
          [#:bootstrap bootstrap boolean? #t]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[random-forest-regressor-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[random-forest-regressor-result #:n-features-in #:feature-importances]
              @defproc[(random-forest-regressor-result? [v any/c]) boolean?]
              @defproc[(random-forest-regressor-result-n-features-in
                        [result random-forest-regressor-result?])
                       exact-positive-integer?]
              @defproc[(random-forest-regressor-predict
                        [result random-forest-regressor-result?]
                        [X host-matrix?])
                       host-vector?])]{

A fit, the number of columns of its rows, and for each row of @racket[X] the mean over
the trees of the target of the leaf it reaches, added in the order of the trees, in a
float64 host-vector.}

@defproc[(extra-trees-regressor-fit
          [X host-matrix?]
          [y host-vector?]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           1.0]
          [#:bootstrap bootstrap boolean? #f]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f]
          [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         extra-trees-regressor-result?]{

Grows trees as @racket[random-forest-regressor-fit] does, with the thresholds of
@racket[extra-trees-classifier-fit].

@examples[#:eval ev #:label #f
(define mild (extra-trees-regressor-fit days (list->host-vector '(14 16 21 5))))
(extra-trees-regressor-predict mild (list*->host-matrix '((2.8) (9))))
]}

@defproc[(extra-trees-regressor-params
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators exact-positive-integer? 100]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           1.0]
          [#:bootstrap bootstrap boolean? #f]
          [#:max-samples max-samples
           (or/c #f exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[extra-trees-regressor-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[extra-trees-regressor-result #:n-features-in #:feature-importances]
              @defproc[(extra-trees-regressor-result? [v any/c]) boolean?]
              @defproc[(extra-trees-regressor-result-n-features-in
                        [result extra-trees-regressor-result?])
                       exact-positive-integer?]
              @defproc[(extra-trees-regressor-predict
                        [result extra-trees-regressor-result?]
                        [X host-matrix?])
                       host-vector?])]{

A fit, the number of columns of its rows, and the mean target of rows of @racket[X], as
for @racket[random-forest-regressor-fit].}

@deftogether[(@defproc[(random-forest-classifier-result-feature-importances
                        [result random-forest-classifier-result?])
                       host-vector?]
              @defproc[(extra-trees-classifier-result-feature-importances
                        [result extra-trees-classifier-result?])
                       host-vector?]
              @defproc[(random-forest-regressor-result-feature-importances
                        [result random-forest-regressor-result?])
                       host-vector?]
              @defproc[(extra-trees-regressor-result-feature-importances
                        [result extra-trees-regressor-result?])
                       host-vector?])]{

The importance of each column, in a float64 host-vector: the mean, over the trees
that are more than a leaf, of each tree's importances as
@racket[decision-tree-classifier-result-feature-importances] defines them, taken as
shares of their total. If no tree is more than a leaf, or the total is not more than
0, the result is zeros, where scikit-learn gives NaN for a total of 0.

@examples[#:eval ev #:label #f
(random-forest-classifier-result-feature-importances grove)
]}

@(close-eval ev)
