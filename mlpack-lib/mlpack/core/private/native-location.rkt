#lang racket/base

(require (for-syntax racket/base
                     (only-in "native-package.rkt" native-package))
         (only-in racket/match match match*)
         ;; whole-module: define-runtime-module-path-index and its expression need
         ;; bindings only-in strips
         racket/runtime-path
         (only-in "exn.rkt" raise-mlpack)
         (only-in "native-package.rkt" native-package this-platform))

(provide native-libs-dir
         replace-advice)

;; `raco exe` puts the module that this names in the executable.
(define-runtime-module-path-index package-index (or (native-package) 'racket/base))

(define (override)
  (match (getenv "MLPACK_NATIVE_LIB_PATH")
    [(or #f "") #f]
    [dir dir]))

(define (replace-advice #:newer? [newer? #f])
  (match (override)
    [#f
     (format "replace it with `raco pkg update ~a`"
             (if newer?
                 "mlpack-lib"
                 (native-package)))]
    [dir (format "it comes from MLPACK_NATIVE_LIB_PATH, which is ~a" dir)]))

(define (raise-not-installed advice)
  (raise-mlpack 'mlpack "libmlpackrkt is not installed\n  ~a" advice))

(define (checkout-advice package dir)
  (format (match package
            ['mlpack-aarch64-linux
             "in a checkout, `scripts/release/build-linux.sh built` builds it: copy built/lib* to ~a"]
            [_ "in a checkout, `nix run .#copy-native-libs` puts it in ~a"])
          dir))

(define (packaged-libs-dir package index)
  (define dir
    (with-handlers ([exn:fail:filesystem:missing-module?
                     (lambda (_)
                       (raise-not-installed (format "install it with `raco pkg install ~a`"
                                                    package)))])
      (simplify-path (dynamic-require index 'native-libs-dir))))
  (unless (directory-exists? dir)
    (raise-not-installed (checkout-advice package dir)))
  dir)

(define (native-libs-dir #:package [package (native-package)] #:index [index package-index])
  (match* ((override) package)
    [(#f #f)
     (raise-not-installed
      (format
       "mlpack has none for ~a; to use your own, set MLPACK_NATIVE_LIB_PATH to a directory whose lib/ holds it"
       this-platform))]
    [(#f _) (packaged-libs-dir package index)]
    [(dir _) (simplify-path (path->complete-path (build-path dir "lib")))]))
