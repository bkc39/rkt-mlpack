#lang racket/base

(require (only-in racket/file call-with-atomic-output-file file->bytes make-directory*)
         (only-in "exn.rkt" raise-mlpack))

(provide not-staged-advice
         pre-installer
         stage-native-libs!
         staged?)

(define not-staged-advice
  "build it with nix (`nix develop` stages it), or set MLPACK_NATIVE_LIB_PATH to a directory whose lib/ holds it and reinstall")

(define (library? file)
  (regexp-match? #rx"^libmlpackrkt[.]" file))

(define (staged? dir)
  (and (directory-exists? dir) (ormap library? (directory-list dir))))

(define (stage-native-libs! source-dir dest-dir)
  (unless (staged? source-dir)
    (raise-mlpack 'mlpack "no libmlpackrkt to stage\n  looked in: ~a" source-dir))
  (make-directory* dest-dir)
  (for ([file (in-list (directory-list source-dir))]
        #:when (library? file))
    ;; A rename, since rewriting a library in place faults a process that has
    ;; it mapped.
    (call-with-atomic-output-file (build-path dest-dir file)
                                  (lambda (out tmp)
                                    (write-bytes (file->bytes (build-path source-dir file)) out)
                                    (file-or-directory-permissions tmp #o755)))))

(define (pre-installer _collections-top-path this-collection-path _user-specific?)
  (define native-libs-dir (build-path this-collection-path "native-libs"))
  (define override (getenv "MLPACK_NATIVE_LIB_PATH"))
  (cond
    [override (stage-native-libs! (build-path override "lib") native-libs-dir)]
    [(staged? native-libs-dir) (void)]
    [else
     (eprintf "mlpack: libmlpackrkt is not staged in ~a; ~a\n" native-libs-dir not-staged-advice)]))
