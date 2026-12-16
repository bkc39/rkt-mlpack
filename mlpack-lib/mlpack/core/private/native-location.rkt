#lang racket/base

(require (only-in racket/match match)
         (only-in "exn.rkt" raise-mlpack))

(provide native-advice
         native-libs-dir)

;; A Racket built as a Unix program, such as Nix's, calls macOS darwin.
(define native-packages
  (hash "x86_64-linux" 'mlpack-x86_64-linux
        "x86_64-linux-natipkg" 'mlpack-x86_64-linux
        "aarch64-macosx" 'mlpack-aarch64-macosx
        "aarch64-darwin" 'mlpack-aarch64-macosx))

(define override-advice
  "to use a library built by hand, set MLPACK_NATIVE_LIB_PATH to a directory whose lib/ holds it")

(define (this-platform)
  (path->string (system-library-subpath #f)))

(define (native-advice verb [platform (this-platform)])
  (match (hash-ref native-packages platform #f)
    [#f (format "mlpack has no library for ~a; ~a" platform override-advice)]
    [package (format "~a it with `raco pkg ~a ~a`; ~a" verb verb package override-advice)]))

(define (packaged-dir package)
  (with-handlers ([exn:fail:filesystem:missing-module? (lambda (_) #f)])
    (simplify-path (dynamic-require package 'native-libs-dir))))

(define (native-libs-dir [platform (this-platform)])
  (match (getenv "MLPACK_NATIVE_LIB_PATH")
    [(or #f "")
     (define package (hash-ref native-packages platform #f))
     (or (and package (packaged-dir package))
         (raise-mlpack 'mlpack
                       "libmlpackrkt is not installed\n  ~a"
                       (native-advice "install" platform)))]
    [dir (simplify-path (path->complete-path (build-path dir "lib")))]))
