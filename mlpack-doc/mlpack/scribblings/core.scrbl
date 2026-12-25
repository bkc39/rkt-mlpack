#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/flonum))

@title[#:tag "core"]{Arrays, results, threads and errors}

@defmodule[mlpack/core #:no-declare]
@declare-exporting[mlpack/core mlpack]

@(define ev (make-mlpack-eval '(require racket/flonum)))

@section[#:tag "matrices"]{Matrices}

A @deftech{host matrix} holds double-precision numbers, the @racket['float64]
dtype, with one sample per row and one feature per column. Some results are
matrices of whole numbers, @racket['int64], which no algorithm takes as data. A
matrix has at least one row and one column, and no procedure changes it.

@defproc[(host-matrix? [v any/c]) boolean?]{

Whether @racket[v] is a @tech{host matrix}.}

@deftogether[(
@defproc[(list*->host-matrix [rows (listof (listof real?))]) host-matrix?]
@defproc[(host-matrix->list* [m host-matrix?]) (listof (listof (or/c flonum? exact-integer?)))])]{

Convert between a matrix and the list of its rows.

@examples[#:eval ev #:label #f
(define m (list*->host-matrix '((1 2) (3 4) (5 6))))
m
(host-matrix->list* m)
(eval:error (list*->host-matrix '((1 2) (3))))
]}

@deftogether[(
@defproc[(flvector->host-matrix [xs flvector?]
                                [rows exact-positive-integer?]
                                [cols exact-positive-integer?])
         host-matrix?]
@defproc[(host-matrix->flvector [m host-matrix?]) flvector?])]{

Convert between a @racket['float64] matrix and its elements, row by row.

@examples[#:eval ev #:label #f
(flvector->host-matrix (flvector 1.0 2.0 3.0 4.0 5.0 6.0) 3 2)
(host-matrix->flvector m)
]}

@deftogether[(
@defproc[(host-matrix-rows [m host-matrix?]) exact-positive-integer?]
@defproc[(host-matrix-cols [m host-matrix?]) exact-positive-integer?]
@defproc[(host-matrix-dtype [m host-matrix?]) (or/c 'float64 'int64)]
@defproc[(host-matrix-ref [m host-matrix?]
                          [row exact-nonnegative-integer?]
                          [col exact-nonnegative-integer?])
         (or/c flonum? exact-integer?)])]{

The shape and dtype of @racket[m], and its element at @racket[row] and @racket[col], which
count from 0.

@examples[#:eval ev #:label #f
(list (host-matrix-rows m) (host-matrix-cols m))
(host-matrix-ref m 2 0)
]}

@section[#:tag "vectors"]{Vectors}

A @deftech{host vector} holds double-precision numbers or 64-bit integers, such
as cluster labels.

@defproc[(host-vector? [v any/c]) boolean?]{

Whether @racket[v] is a @tech{host vector}.}

@deftogether[(
@defproc[(list->host-vector [xs (listof real?)]
                            [#:dtype dtype (or/c 'float64 'int64) _inferred])
         host-vector?]
@defproc[(host-vector->list [v host-vector?]) (listof real?)])]{

Convert between a vector and a list. Without @racket[dtype], a list of only exact
integers makes an @racket['int64] vector, and any other a @racket['float64] one.

@examples[#:eval ev #:label #f
(list->host-vector '(0 1 1))
(list->host-vector '(0 1 1) #:dtype 'float64)
(host-vector->list (list->host-vector '(0.5 1)))
]}

@deftogether[(
@defproc[(flvector->host-vector [xs flvector?]) host-vector?]
@defproc[(host-vector->flvector [v host-vector?]) flvector?])]{

Convert between a @racket['float64] vector and an flvector.

@examples[#:eval ev #:label #f
(host-vector->flvector (flvector->host-vector (flvector 0.5 1.5)))
]}

@deftogether[(
@defproc[(host-vector-length [v host-vector?]) exact-nonnegative-integer?]
@defproc[(host-vector-dtype [v host-vector?]) (or/c 'float64 'int64)]
@defproc[(host-vector-ref [v host-vector?] [i exact-nonnegative-integer?]) real?])]{

The length and element type of @racket[v], and its element at @racket[i].

@examples[#:eval ev #:label #f
(define labels (list->host-vector '(0 1 1)))
(list (host-vector-length labels) (host-vector-dtype labels) (host-vector-ref labels 2))
]}

@section[#:tag "results"]{Results}

@defform[(let-result ([(binding ...) result] ...) body ...+)
         #:grammar ([binding name
                             [name accessor]])]{

Binds each @racket[name] in the @racket[body]s, as @racket[let-values] does. The accessor is
written without its type: @racket[labels] is @racket[kmeans-result-labels] for a k-means
result and @racket[dbscan-result-labels] for a DBSCAN one. A @racket[name] alone also names
the accessor. A @racket[result] that is not a result of this library, or that lacks one of its
clause's accessors, raises @racket[exn:fail:mlpack] before any accessor of that clause is called.

@examples[#:eval ev #:label #f
(define corners (list*->host-matrix '((0 0) (0 1) (9 9))))
(let-result ([(centroids [iterations n-iter]) (kmeans-fit corners #:n-clusters 2)]
             [(mean) (pca-fit corners)])
  (list centroids iterations mean))
(eval:error (let-result ([(lables) (pca-fit corners)]) lables))
]}

@section[#:tag "thread-count"]{Threads}

@defparam[current-thread-count n exact-positive-integer?]{

The most processors a call uses on Linux. It starts as the number of processors,
or as the environment variable @envvar{OMP_NUM_THREADS}, and is at most four
times that. Small problems use fewer. Calls that run side by side with the same
number share the machine, while those with different numbers above one take turns.
On macOS it changes nothing: mlpack's own loops use one thread, and Accelerate, macOS's
BLAS, may use more. For fits side by side, see @secref["threads"].}

@section[#:tag "native-library"]{The native library}

A package of its own holds mlpack for each platform, and @exec{raco exe} puts it
in an executable. To use one that you built, set the environment variable
@envvar{MLPACK_NATIVE_LIB_PATH} to a directory whose @filepath{lib} holds it,
before Racket starts.

@section[#:tag "errors"]{Errors and version}

@defstruct*[(exn:fail:mlpack exn:fail) ()]{

Raised when a procedure refuses its arguments or mlpack fails. The message starts
with the procedure and the argument. mlpack has no use for infinities and
@racket[+nan.0], so every algorithm refuses them:

@examples[#:eval ev #:label #f
(eval:error (kmeans-fit (list*->host-matrix '((1 2) (3 +nan.0))) #:n-clusters 1))
]}

@defthing[mlpack-version string?]{

The version of mlpack.

@examples[#:eval ev #:label #f
mlpack-version
]}

@(close-eval ev)
