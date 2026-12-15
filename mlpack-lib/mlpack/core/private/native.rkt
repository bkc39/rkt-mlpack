#lang racket/base

(require (only-in ffi/unsafe
                  _fun
                  _int64
                  _string/utf-8
                  ffi-lib
                  get-ffi-obj
                  malloc
                  memcpy
                  ptr-set!
                  void/reference-sink)
         (only-in ffi/unsafe/define define-ffi-definer)
         (only-in ffi/unsafe/define/conventions convention:hyphen->underscore)
         (only-in racket/match match)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in "exn.rkt" raise-mlpack)
         (only-in "install-native.rkt" not-staged-advice staged?))

(provide call-native
         current-thread-count
         define-native
         load-library
         mlpack-version
         native-libs-dir)

(define-runtime-path native-libs-dir "../../native-libs")

(define abi-version 1)

(define (load-problem dir loader-message)
  (if (staged? dir)
      (format "libmlpackrkt is staged but would not load\n  found in: ~a\n  the loader said: ~a"
              dir
              loader-message)
      (format "libmlpackrkt is not staged\n  looked in: ~a\n  ~a" dir not-staged-advice)))

(define (load-library dir #:expecting [expected abi-version])
  (define library
    (with-handlers ([exn:fail? (lambda (e)
                                 (raise-mlpack 'mlpack "~a" (load-problem dir (exn-message e))))])
      (ffi-lib (build-path dir "libmlpackrkt"))))
  (define found
    ((get-ffi-obj "mlpackrkt_abi_version" library (_fun -> _int64) (lambda () (lambda () 0)))))
  (unless (= found expected)
    (raise-mlpack 'mlpack
                  "libmlpackrkt is stale: it has ABI version ~a, expected ~a\n  found in: ~a\n  ~a"
                  found
                  expected
                  dir
                  not-staged-advice))
  library)

(define-ffi-definer define-native
                    (load-library (simplify-path native-libs-dir))
                    #:make-c-id convention:hyphen->underscore)

(define-native mlpackrkt-default-threads (_fun -> _int64))
(define-native mlpackrkt-mlpack-version (_fun -> _string/utf-8))

(define mlpack-version (mlpackrkt-mlpack-version))

(define most-threads 4096)

(define current-thread-count
  (make-parameter (mlpackrkt-default-threads)
                  (lambda (n)
                    (unless (and (exact-integer? n) (<= 1 n most-threads))
                      (raise-mlpack 'current-thread-count
                                    "expected an exact integer from 1 to ~a, got ~e"
                                    most-threads
                                    n))
                    n)
                  'current-thread-count))

;; struct mlpackrkt_call in shim/include/mlpackrkt.h
(define message-offset 8)
(define message-size 1024)

(define (new-call)
  (define call (malloc (+ message-offset message-size) 'atomic-interior))
  (ptr-set! call _int64 (current-thread-count))
  call)

(define (call-message call)
  (define buffer (make-bytes message-size))
  (memcpy buffer 0 call message-offset message-size)
  (match (regexp-match #rx#"^[^\0]*" buffer)
    [(list text) (bytes->string/utf-8 text #\?)]))

(define (run entry call)
  (with-handlers ([(lambda (_) #t) values])
    (entry call)))

(define (call-native who entry)
  (define call (new-call))
  (define worker (thread #:pool 'own #:keep 'results (lambda () (run entry call))))
  (define status
    (parameterize-break
     #f
     (thread-wait worker (lambda () (raise-mlpack who "the thread running it was killed")))))
  ;; entry closes over the arrays mlpack is reading and writing.
  (void/reference-sink entry call)
  (match status
    [0 (void)]
    [1 (raise-mlpack who "~a" (call-message call))]
    [failure (raise failure)]))
