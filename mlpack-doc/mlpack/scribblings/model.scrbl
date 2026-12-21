#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/file))

@title[#:tag "model"]{Saving models}

@defmodule[mlpack/model #:no-declare]
@declare-exporting[mlpack/model mlpack]

@(define ev (make-mlpack-eval #:writable (list (find-system-path 'temp-dir)) '(require racket/file)))

Any result of a fit can be saved to a file or a byte string, and loaded as the same
model. A loaded model predicts and transforms as the saved one did, bit for bit, and
its accessors return what the saved one's did. Saving a loaded model again gives the
same bytes as long as mlpack's version is the same. The same model always saves to the
same bytes.

A saved model holds no code. A file that is damaged, cut short, too long, or not a
saved model is refused; a file whose numbers cannot make a model is refused. A file
written by a later version of this library may be refused. Load only files you trust:
a file can be made by hand to load a model that predicts nonsense.

Nearest neighbours, kernel density and AdaBoost cannot be saved yet.

@defproc[(save-model [model any/c] [path path-string?]) void?]{

Writes @racket[model] to @racket[path], replacing any file there. The file is first
written to a new file beside it and then renamed, so @racket[path] holds either the
old file or the new one, never part of one. A model that cannot be saved leaves
@racket[path] as it was.

@examples[#:eval ev #:label #f
(define fruit (list*->host-matrix '((150 7) (170 8) (140 7) (110 19) (120 18))))
(define sorts (decision-tree-classifier-fit fruit '(apple apple apple banana banana)))
(define path (make-temporary-file))
(save-model sorts path)
]}

@defproc[(load-model [path path-string?]) any/c]{

Reads the model that @racket[save-model] wrote to @racket[path].

@examples[#:eval ev #:label #f
(decision-tree-classifier-predict (load-model path)
                                  (list*->host-matrix '((160 9) (115 15))))
]}

@defproc[(model->bytes [model any/c]) bytes?]{

Returns the bytes that @racket[save-model] writes for @racket[model].

@examples[#:eval ev #:label #f
(define scaler (standard-scaler-fit (list*->host-matrix '((1 5) (3 5)))))
(bytes-length (model->bytes scaler))
]}

@defproc[(bytes->model [bytes bytes?]) any/c]{

Returns the model that @racket[model->bytes] made @racket[bytes] from.

@examples[#:eval ev #:label #f
(standard-scaler-result-mean (bytes->model (model->bytes scaler)))
(eval:error (bytes->model #"not a model"))
]}
