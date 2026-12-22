#lang racket/base

(require (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in racket/file file->bytes make-temporary-file)
         (only-in "model/private/format.rkt" decode encode kind-of))

(provide bytes->model
         load-model
         model->bytes
         save-model)

(define (check-path who path)
  (unless (path-string? path)
    (raise-mlpack who "path: expected a path or string, got ~e" path)))

;; Writes beside the file and renames over it, so that a reader sees the old file
;; or the new one; the temporary file goes unless the rename happened.
(define (replace-file dir name b)
  (define template (string-append (regexp-replace* #rx"~" (path->string name) "~~") ".~a.tmp"))
  (define temporary #f)
  (define renamed? #f)
  (dynamic-wind
   void
   (lambda ()
     (set! temporary (make-temporary-file template #f dir))
     (call-with-output-file temporary (lambda (out) (void (write-bytes b out))) #:exists 'truncate)
     (rename-file-or-directory temporary (build-path dir name) #t)
     (set! renamed? #t))
   (lambda ()
     (when (and temporary (not renamed?))
       (with-handlers ([exn:fail:filesystem? void])
         (delete-file temporary))))))

(define/who (model->bytes who model) (encode who (kind-of who model) model))

(define/who (bytes->model who bytes)
  (unless (bytes? bytes)
    (raise-mlpack who "bytes: expected a byte string, got ~e" bytes))
  (decode who bytes))

(define/who (save-model who model path)
  (define kind (kind-of who model))
  (check-path who path)
  (define b (encode who kind model))
  (define (cannot-write message)
    (raise-mlpack who "cannot write ~a: ~a" path message))
  (define-values (dir name must-be-directory?) (split-path (path->complete-path path)))
  (if (or must-be-directory? (not (path? name)))
      (cannot-write "the path names a directory")
      (with-handlers ([exn:fail:filesystem? (lambda (e) (cannot-write (exn-message e)))])
        (replace-file dir name b))))

(define/who (load-model who path)
  (check-path who path)
  (define b
    (with-handlers ([exn:fail:filesystem?
                     (lambda (e) (raise-mlpack who "cannot read ~a: ~a" path (exn-message e)))])
      (file->bytes path)))
  (decode who b))
