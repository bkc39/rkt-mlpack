#lang racket/base

(require (only-in compiler/find-exe find-exe)
         (only-in ffi/unsafe _fun _int64)
         (only-in mlpack/core/private/native define-native load-library)
         (only-in mlpack/core/private/native-location native-libs-dir)
         (only-in mlpack/core/private/native-package native-package this-platform)
         (only-in pkg/lib pkg-directory)
         (only-in racket/file delete-directory/files make-temporary-directory)
         (only-in racket/match match match-define)
         (only-in racket/port with-output-to-string)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in racket/system system*)
         rackunit
         (only-in setup/getinfo get-info/full))

(define-runtime-path print-inertia "programs/print-inertia.rkt")

(define (call-with-directory proc)
  (define dir (make-temporary-directory))
  (dynamic-wind void (lambda () (proc dir)) (lambda () (delete-directory/files dir))))

(define (call-with-environment name value thunk)
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (putenv name value)
    (thunk)))

(define (call-without-override thunk)
  (call-with-environment "MLPACK_NATIVE_LIB_PATH" "" thunk))

(define update-native (regexp (format "replace it with `raco pkg update ~a`$" (native-package))))

(module checkout racket/base
  (provide native-libs-dir)
  (define native-libs-dir (string->path "/no/such/native-libs")))

(test-case "mlpack-lib depends on the package of every platform that has one"
  (define deps ((get-info/full (pkg-directory "mlpack-lib")) 'deps))
  (define platforms
    (for/list ([dep (in-list deps)]
               #:when (member '#:platform dep))
      (match dep
        [(list package '#:platform platform '#:version _)
         (check-equal? (native-package platform) (string->symbol package))
         platform])))
  (check-equal? (sort platforms string<?)
                '("aarch64-darwin" "aarch64-linux"
                                   "aarch64-linux-natipkg"
                                   "aarch64-macosx"
                                   "x86_64-linux"
                                   "x86_64-linux-natipkg")))

(test-case "the platform's package holds the library"
  (call-without-override (lambda ()
                           (define name
                             (path-replace-extension "libmlpackrkt" (system-type 'so-suffix)))
                           (check-true (file-exists? (build-path (native-libs-dir) name))))))

(test-case "the variable names another directory"
  (call-with-environment "MLPACK_NATIVE_LIB_PATH"
                         "/opt/mlpack"
                         (lambda ()
                           (check-equal? (native-libs-dir) (string->path "/opt/mlpack/lib"))
                           (check-equal? (native-libs-dir #:package #f)
                                         (string->path "/opt/mlpack/lib")))))

(test-case "a library that is not installed says what to do"
  (call-without-override
   (lambda ()
     (check-false (native-package "riscv64-linux"))
     (check-exn (regexp (format "^mlpack: libmlpackrkt is not installed\n  mlpack has none for ~a; "
                                this-platform))
                (lambda () (native-libs-dir #:package #f)))
     (check-exn
      #rx"^mlpack: libmlpackrkt is not installed\n  install it with `raco pkg install mlpack-vax`$"
      (lambda ()
        (native-libs-dir #:package 'mlpack-vax #:index (module-path-index-join 'mlpack-vax #f)))))))

(define checkout-advice
  '(("`nix run .#copy-native-libs` puts it in "
     ("x86_64-linux" "x86_64-linux-natipkg" "aarch64-macosx" "aarch64-darwin"))
    ("`scripts/release/build-linux.sh built` builds it: copy built/lib* to "
     ("aarch64-linux" "aarch64-linux-natipkg"))))

(test-case "a checkout without the library says how to build it on each platform"
  (define checkout (module-path-index-join '(submod mlpack/tests/native-library-test checkout) #f))
  (call-without-override
   (lambda ()
     (for ([row (in-list checkout-advice)])
       (match-define (list advice platforms) row)
       (define expected
         (format "mlpack: libmlpackrkt is not installed\n  in a checkout, ~a/no/such/native-libs"
                 advice))
       (for ([platform (in-list platforms)])
         (check-exn (regexp (format "^~a$" (regexp-quote expected)))
                    (lambda () (native-libs-dir #:package (native-package platform) #:index checkout))
                    platform))))))

(test-case "a library that does not load says what to do"
  (call-with-directory
   (lambda (dir)
     (call-without-override (lambda ()
                              (check-exn #rx"^mlpack: libmlpackrkt would not load\n  looked in: "
                                         (lambda () (load-library dir)))
                              (for ([name (in-list '("libmlpackrkt.so" "libmlpackrkt.dylib"))])
                                (call-with-output-file (build-path dir name)
                                                       (lambda (out) (write-string "junk" out))))
                              (check-exn update-native (lambda () (load-library dir)))))
     (call-with-environment
      "MLPACK_NATIVE_LIB_PATH"
      "/opt/mlpack"
      (lambda ()
        (check-exn #rx"\n  it comes from MLPACK_NATIVE_LIB_PATH, which is /opt/mlpack$"
                   (lambda () (load-library dir))))))))

(test-case "a library that does not match says which package to update"
  (call-without-override
   (lambda ()
     (define dir (native-libs-dir))
     (define ((loading expected))
       (load-library dir #:expecting expected))
     (check-exn
      #rx"^mlpack: libmlpackrkt does not match mlpack-lib: it has ABI version 1, expected 99\n"
      (loading 99))
     (check-exn update-native (loading 99))
     (check-exn #rx"replace it with `raco pkg update mlpack-lib`$" (loading 0))
     (check-exn
      #rx"^mlpack: libmlpackrkt does not match mlpack-lib: it has no mlpackrkt-no-such-entry"
      (lambda ()
        (define-native mlpackrkt-no-such-entry (_fun -> _int64))
        (mlpackrkt-no-such-entry))))))

(define (raco . arguments)
  (check-true (apply system* (find-exe) "-N" "raco" "-l-" "raco" arguments)))

;; The distribution moves, so that nothing can be found where it was built.
(define (distribute program dir)
  (define distribution (build-path dir "distribution"))
  (define elsewhere (build-path dir "elsewhere"))
  (raco "distribute" distribution program)
  (delete-file program)
  (rename-file-or-directory distribution elsewhere)
  (build-path elsewhere "bin" "print-inertia"))

(test-case "an executable brings the library"
  (call-with-directory
   (lambda (dir)
     (define program (build-path dir "print-inertia"))
     (raco "exe" "-o" program print-inertia)
     ;; `raco distribute` crashes in a Racket built as a Unix program on macOS.
     (define moved
       (if (equal? this-platform "aarch64-darwin")
           program
           (distribute program dir)))
     (check-equal? (call-without-override (lambda ()
                                            (with-output-to-string (lambda () (system* moved)))))
                   "4.0"))))
