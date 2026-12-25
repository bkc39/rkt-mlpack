#lang racket/base

(require (only-in compiler/find-exe find-exe)
         mlpack
         (only-in racket/file file->bytes make-temporary-directory)
         (only-in racket/port with-output-to-string)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in racket/system system*)
         rackunit)

(define-runtime-path save-too-large "programs/save-too-large.rkt")

(define (scaler-of rows)
  (max-abs-scaler-fit (list*->host-matrix rows)))

(define old (scaler-of '((1 5) (3 5))))
(define new (scaler-of '((0 1) (4 9))))

(define (call-with-saved proc)
  (define dir (make-temporary-directory "rkt-mlpack-save-~a"))
  (define path (build-path dir "scaler.model"))
  (save-model old path)
  (proc path)
  (check-equal? (map path->string (directory-list dir)) '("scaler.model")))

(define (guarding file-guard)
  (make-security-guard (current-security-guard) (lambda (who _path _modes) (file-guard who)) void))

(define (refuse-rename who)
  (when (eq? who 'rename-file-or-directory)
    (raise (exn:fail:filesystem "refused" (current-continuation-marks)))))

(test-case "a file that cannot be renamed leaves the old one and no temporary file"
  (call-with-saved (lambda (path)
                     (check-exn #rx"^save-model: cannot write .*scaler.model: refused$"
                                (lambda ()
                                  (parameterize ([current-security-guard (guarding refuse-rename)])
                                    (save-model new path))))
                     (check-equal? (file->bytes path) (model->bytes old)))))

(test-case "a write that fails partway leaves the old file and no temporary file"
  (call-with-saved
   (lambda (path)
     (define said
       (with-output-to-string (lambda ()
                                (check-true (system* "/bin/sh"
                                                     "-c"
                                                     "trap '' XFSZ; ulimit -f 100; exec \"$@\""
                                                     "sh"
                                                     (find-exe)
                                                     save-too-large
                                                     path)))))
     (check-regexp-match #rx"^save-model: cannot write .*scaler.model: error writing" said)
     (check-equal? (file->bytes path) (model->bytes old)))))

;; Counts the file system calls down, and breaks this thread at the last.
(define ((break-at n) _who)
  (set! n (sub1 n))
  (when (zero? n)
    (break-thread (current-thread))))

(test-case "a break at any file system call leaves the old file or the new one, and no temporary file"
  (define left
    (for/list ([n (in-range 1 12)])
      (define after #f)
      (call-with-saved (lambda (path)
                         (define guard (guarding (break-at n)))
                         (with-handlers ([exn:break? void])
                           (parameterize ([current-security-guard guard])
                             (save-model new path))
                           (sleep))
                         (set! after (file->bytes path))))
      after))
  (check-not-false (member (model->bytes old) left))
  (check-equal? (remove* (map model->bytes (list old new)) left) '()))

(test-case "a new file has the permissions that open-output-file gives, and a replaced one keeps its own"
  (define dir (make-temporary-directory "rkt-mlpack-save-~a"))
  (define plain (build-path dir "plain"))
  (define path (build-path dir "scaler.model"))
  (define (bits p)
    (file-or-directory-permissions p 'bits))
  (call-with-output-file plain void)
  (save-model old path)
  (check-equal? (bits path) (bits plain))
  (for ([mode (in-list '(#o600 #o664 #o444))])
    (file-or-directory-permissions path mode)
    (save-model new path)
    (check-equal? (bits path) mode)))
