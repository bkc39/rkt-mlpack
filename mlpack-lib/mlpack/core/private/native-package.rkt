#lang racket/base

(provide native-package
         this-platform)

(define this-platform (path->string (system-library-subpath #f)))

;; mlpack-lib's dependencies name the same platforms. A Racket built as a Unix
;; program, such as Nix's, calls macOS darwin, and one that takes its C libraries
;; from packages calls Linux linux-natipkg.
(define native-packages
  (hash "x86_64-linux" 'mlpack-x86_64-linux
        "x86_64-linux-natipkg" 'mlpack-x86_64-linux
        "aarch64-linux" 'mlpack-aarch64-linux
        "aarch64-linux-natipkg" 'mlpack-aarch64-linux
        "aarch64-macosx" 'mlpack-aarch64-macosx
        "aarch64-darwin" 'mlpack-aarch64-macosx))

(define (native-package [platform this-platform])
  (hash-ref native-packages platform #f))
