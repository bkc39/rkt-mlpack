#lang scribble/manual

@title{mlpack: machine learning on the CPU}
@author{bkc}

This library binds @hyperlink["https://www.mlpack.org"]{mlpack}, a library of
classical machine-learning algorithms. Each algorithm is a few plain procedures
over matrices with one sample per row, with scikit-learn's parameters and
defaults.

@bold{License.} This package is distributed under Apache-2.0.

@bold{Acknowledgements.} mlpack is developed by Ryan Curtin and the mlpack
contributors, on Conrad Sanderson and Ryan Curtin's Armadillo and the ensmallen
optimization library. The tests compare results with scikit-learn.

@bold{AI Disclosure.} This package and its documentation were created with the
use of AI tools.

Install it with @exec{raco pkg install mlpack}, which brings mlpack itself. It
needs Racket 9.3 or later, on x86-64 or aarch64 Linux with glibc 2.17 or later,
or on arm64 macOS 14 or later. An x86-64 processor needs SSE4.2. On any other
platform @racket[(require mlpack)] raises an error that says so, unless the
environment variable @envvar{MLPACK_NATIVE_LIB_PATH} names a directory whose
@filepath{lib/} holds a @filepath{libmlpackrkt} compiled for it.

@local-table-of-contents[]

@include-section["guide.scrbl"]
@include-section["reference.scrbl"]
