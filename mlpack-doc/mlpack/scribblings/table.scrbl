#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label datasets/core
                     mlpack
                     racket/base
                     racket/contract/base))

@title[#:tag "table"]{Tables}

@defmodule[mlpack/table #:no-declare]
@declare-exporting[mlpack/table mlpack]

@(define ev (make-mlpack-eval '(require datasets/core)))

@defproc[(table->host-matrix [table dataset-table?]
                             [#:columns columns (or/c #f (non-empty-listof string?)) #f])
         host-matrix?]{

A @tech{host matrix} of the columns that @racket[columns] names, in its order, or
of every column in the table's. Each must hold real numbers with none missing.

@examples[#:eval ev #:label #f
(define air (load-dataset-table 'airquality))
(table->host-matrix air #:columns '("wind" "temp"))
(eval:error (table->host-matrix air))
]}

@(close-eval ev)
