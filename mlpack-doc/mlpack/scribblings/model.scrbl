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

Any result of a fit can be saved to a file or a byte string and loaded again. On the
machine that saved it, a loaded model predicts and transforms as the saved one did, bit
for bit. On another machine the last digits can differ, and the features of
@racket[nystroem-transform] can be turned. The same model always saves to the same
bytes.

A saved model holds no code. A file that is damaged or is not a saved model is refused,
and so may be a file written by a later version of this library. Load only files you
trust: a file made by hand can load as a model that predicts nonsense.

Loading a model of @secref["neighbors"] or a kernel density model reads its rows and
builds its tree again, which takes about twice as long as the fit did.

@defproc[(save-model [model any/c] [path path-string?]) void?]{

Writes @racket[model] to @racket[path], replacing any file there. The file is first
written to a new file beside it and then renamed, so @racket[path] holds either the
old file or the new one, never part of one. The new file has the permission bits of the
one it replaces, and a symbolic link at @racket[path] is replaced, not followed. A
model that cannot be saved leaves @racket[path] as it was.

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
