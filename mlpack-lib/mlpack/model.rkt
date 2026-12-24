#lang racket/base

(require (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/scalars check-bytes check-path)
         (only-in racket/file call-with-atomic-output-file file->bytes)
         (only-in "model/private/format.rkt" decode encode kind-of))

(provide bytes->model
         load-model
         model->bytes
         save-model)

(define/who (model->bytes who model) (encode who (kind-of who model) model))

(define/who (bytes->model who bytes)
  (check-bytes who 'bytes bytes)
  (decode who bytes))

(define/who (save-model who model path)
  (define kind (kind-of who model))
  (check-path who 'path path)
  (define b (encode who kind model))
  (define (cannot-write message)
    (raise-mlpack who "cannot write ~a: ~a" path message))
  (define complete (path->complete-path path))
  (define-values (_dir name must-be-directory?) (split-path complete))
  (cond
    [(or must-be-directory? (not (path? name))) (cannot-write "the path names a directory")]
    [else
     (with-handlers ([exn:fail:filesystem? (lambda (e) (cannot-write (exn-message e)))])
       (call-with-atomic-output-file complete
                                     (lambda (out _temporary) (void (write-bytes b out)))))]))

(define/who (load-model who path)
  (check-path who 'path path)
  (define b
    (with-handlers ([exn:fail:filesystem?
                     (lambda (e) (raise-mlpack who "cannot read ~a: ~a" path (exn-message e)))])
      (file->bytes path)))
  (decode who b))
