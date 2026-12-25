#lang racket/base

(require (only-in compiler/find-exe find-exe)
         mlpack
         (only-in racket/file file->bytes make-temporary-directory)
         (only-in racket/match match-define)
         (only-in racket/port port->bytes with-output-to-string)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in racket/system system*)
         rackunit)

(define-runtime-path save-too-large "programs/save-too-large.rkt")

(define (max-abs-scaler-of rows)
  (max-abs-scaler-fit (list*->host-matrix rows)))

(define (old-scaler)
  (max-abs-scaler-of '((1 5) (3 5))))
(define (new-scaler)
  (max-abs-scaler-of '((0 1) (4 9))))

(define (fresh-directory)
  (make-temporary-directory "rkt-mlpack-save-~a"))

(define (call-with-saved proc)
  (define dir (fresh-directory))
  (define path (build-path dir "scaler.model"))
  (save-model (old-scaler) path)
  (begin0 (proc path)
    (check-equal? (map path->string (directory-list dir)) '("scaler.model"))))

(define (bits path)
  (file-or-directory-permissions path 'bits))

(define (guarding file-guard)
  (make-security-guard (current-security-guard) (lambda (who _path _modes) (file-guard who)) void))

(define (refuse-rename who)
  (when (eq? who 'rename-file-or-directory)
    (raise (exn:fail:filesystem "refused" (current-continuation-marks)))))

(test-case "a file name of 252 or 255 bytes saves and loads"
  (define scaler (old-scaler))
  (for ([n (in-list '(252 255))])
    (define path (build-path (fresh-directory) (make-string n #\a)))
    (save-model scaler path)
    (check-equal? (model->bytes (load-model path)) (model->bytes scaler))))

(test-case "a file that cannot be renamed leaves the old one and no temporary file"
  (call-with-saved (lambda (path)
                     (define new (new-scaler))
                     (check-exn #rx"^save-model: cannot write .*scaler.model: refused$"
                                (lambda ()
                                  (parameterize ([current-security-guard (guarding refuse-rename)])
                                    (save-model new path))))
                     (check-equal? (file->bytes path) (model->bytes (old-scaler))))))

(define (save-under-limit blocks path size)
  (with-output-to-string (lambda ()
                           (check-true (system* "/bin/sh"
                                                "-c"
                                                "trap '' XFSZ; ulimit -f \"$1\"; shift; exec \"$@\""
                                                "sh"
                                                (number->string blocks)
                                                (find-exe)
                                                save-too-large
                                                path
                                                (number->string size))))))

(test-case "a write that fails, partway or at its end, leaves the old file and holds no other"
  (for ([limit (in-list '((100 100000) (0 3)))])
    (match-define (list blocks size) limit)
    (call-with-saved
     (lambda (path)
       (define said (save-under-limit blocks path size))
       (check-regexp-match #rx"^save-model: cannot write .*scaler.model: error writing" said)
       (check-regexp-match #rx"\ndeleted files held: \\(\\)\n$" said)
       (check-equal? (file->bytes path) (model->bytes (old-scaler)))))))

(define ((break-at n) _who)
  (set! n (sub1 n))
  (when (zero? n)
    (break-thread (current-thread))))

(test-case "a break at any file system call leaves the old file or the new one, and no temporary file"
  (define new (new-scaler))
  (define left
    (for/list ([n (in-range 1 12)])
      (call-with-saved (lambda (path)
                         (with-handlers ([exn:break? void])
                           (parameterize ([current-security-guard (guarding (break-at n))])
                             (save-model new path))
                           ;; A break that is still pending arrives here.
                           (sleep))
                         (file->bytes path)))))
  (define old-bytes (model->bytes (old-scaler)))
  (define new-bytes (model->bytes new))
  (check-not-false (member old-bytes left))
  (check-not-false (member new-bytes left))
  (check-equal? (remove* (list old-bytes new-bytes) left) '()))

(test-case "a new file has the permissions that open-output-file gives, and a replaced one keeps its own"
  (define dir (fresh-directory))
  (define plain (build-path dir "plain"))
  (define path (build-path dir "scaler.model"))
  (define new (new-scaler))
  (call-with-output-file plain void)
  (save-model (old-scaler) path)
  (check-equal? (bits path) (bits plain))
  (for ([mode (in-list '(#o600 #o664 #o444))])
    (file-or-directory-permissions path mode)
    (save-model new path)
    (check-equal? (bits path) mode)))

(test-case "a private file's replacement is never written to a file that others could have opened"
  (call-with-saved (lambda (path)
                     (define new (new-scaler))
                     (define unguarded (current-security-guard))
                     (define-values (dir _name _directory?) (split-path path))
                     (define seen '())
                     (define (open-others _who)
                       (parameterize ([current-security-guard unguarded])
                         (for ([file (in-list (directory-list dir #:build? #t))]
                               #:unless (equal? file path))
                           (set! seen (cons (cons (bits file) (open-input-file file)) seen)))))
                     (file-or-directory-permissions path #o400)
                     (parameterize ([current-security-guard (guarding open-others)])
                       (save-model new path))
                     (for ([opened (in-list seen)])
                       (match-define (cons mode in) opened)
                       (unless (= mode #o400)
                         (check-equal? (port->bytes in) #""))
                       (close-input-port in))
                     (check-not-false (assv #o400 seen)))))

(test-case "saving to a symbolic link replaces the link and leaves its target"
  (define target (build-path (fresh-directory) "target.model"))
  (define link (build-path (fresh-directory) "link.model"))
  (define old (old-scaler))
  (define new (new-scaler))
  (save-model old target)
  (make-file-or-directory-link target link)
  (save-model new link)
  (check-false (link-exists? link))
  (check-equal? (file->bytes link) (model->bytes new))
  (check-equal? (file->bytes target) (model->bytes old)))
