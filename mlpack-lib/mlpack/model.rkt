#lang racket/base

(require (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/scalars check-bytes check-path)
         (only-in racket/file file->bytes make-temporary-file)
         (only-in "model/private/format.rkt" decode encode kind-of))

(provide bytes->model
         load-model
         model->bytes
         save-model)

(define/who (model->bytes who model) (encode who (kind-of who model) model))

(define/who (bytes->model who bytes)
  (check-bytes who 'bytes bytes)
  (decode who bytes))

(define (delete-if-possible path)
  (with-handlers ([exn:fail:filesystem? void])
    (delete-file path)))

;; Another process may have opened the temporary file, so 'replace makes a new one,
;; which has its permission bits from the start. A port with a buffer would stay
;; open when its last bytes cannot be written.
(define (write-replacement path temporary b)
  (define kept (and (file-exists? path) (file-or-directory-permissions path 'bits)))
  (call-with-output-file* temporary
                          #:exists 'replace
                          #:permissions (or kept #o666)
                          #:replace-permissions? (and kept #t)
                          (lambda (out)
                            (file-stream-buffer-mode out 'none)
                            (write-bytes b out))))

;; The temporary file's name must stay short: the path's can be the longest that
;; the file system allows.
(define (replace-file path dir b)
  (define breaks (current-break-parameterization))
  (parameterize-break
   #f
   (define temporary (make-temporary-file ".mlpack-~a" #:base-dir dir))
   (with-handlers ([(lambda (_) #t) (lambda (e)
                                      (delete-if-possible temporary)
                                      (raise e))])
     (call-with-break-parameterization breaks (lambda () (write-replacement path temporary b)))
     (rename-file-or-directory temporary path #t))))

(define/who (save-model who model path)
  (define kind (kind-of who model))
  (check-path who 'path path)
  (define b (encode who kind model))
  (define (cannot-write message)
    (raise-mlpack who "cannot write ~a: ~a" path message))
  (define complete (path->complete-path path))
  (define-values (dir name must-be-directory?) (split-path complete))
  (cond
    [(or must-be-directory? (not (path? name))) (cannot-write "the path names a directory")]
    [else
     (with-handlers ([exn:fail:filesystem? (lambda (e) (cannot-write (exn-message e)))])
       (replace-file complete dir b))]))

(define/who (load-model who path)
  (check-path who 'path path)
  (define b
    (with-handlers ([exn:fail:filesystem?
                     (lambda (e) (raise-mlpack who "cannot read ~a: ~a" path (exn-message e)))])
      (file->bytes path)))
  (decode who b))
