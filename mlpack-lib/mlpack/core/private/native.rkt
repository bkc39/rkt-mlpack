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
         (only-in ffi/unsafe/custodian make-custodian-at-root)
         (only-in ffi/unsafe/define define-ffi-definer)
         (only-in ffi/unsafe/define/conventions convention:hyphen->underscore)
         (only-in racket/future processor-count)
         (only-in racket/match match)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in "exn.rkt" raise-mlpack)
         (only-in "install-native.rkt" not-staged-advice staged?))

(provide call-native
         current-thread-count
         most-threads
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

(define (raise-stale dir problem)
  (raise-mlpack 'mlpack
                "libmlpackrkt is stale: ~a\n  found in: ~a\n  ~a"
                problem
                dir
                not-staged-advice))

(define (load-library dir #:expecting [expected abi-version])
  (define library
    (with-handlers ([exn:fail? (lambda (e)
                                 (raise-mlpack 'mlpack "~a" (load-problem dir (exn-message e))))])
      (ffi-lib (build-path dir "libmlpackrkt"))))
  (define found
    ((get-ffi-obj "mlpackrkt_abi_version" library (_fun -> _int64) (lambda () (lambda () 0)))))
  (unless (= found expected)
    (raise-stale dir (format "it has ABI version ~a, expected ~a" found expected)))
  library)

(define-ffi-definer define-native
                    (load-library (simplify-path native-libs-dir))
                    #:make-c-id convention:hyphen->underscore
                    #:default-make-fail
                    (lambda (name)
                      (lambda () (raise-stale native-libs-dir (format "it has no ~a" name)))))

(define-native mlpackrkt-default-threads (_fun -> _int64))
(define-native mlpackrkt-mlpack-version (_fun -> _string/utf-8))

(define mlpack-version (mlpackrkt-mlpack-version))

(define default-threads (mlpackrkt-default-threads))

;; OpenMP ends the process when the system refuses it a thread.
(define most-threads (* 4 (max default-threads (processor-count))))

(define current-thread-count
  (make-parameter default-threads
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

(struct raised (value))

(define (run entry call)
  (begin0 (with-handlers ([(lambda (_) #t) raised])
            (entry call))
    ;; entry closes over the arrays mlpack is reading and writing.
    (void/reference-sink entry call)))

;; custodian-shutdown-all waits for a parallel thread's foreign call to return,
;; so the caller's custodian must not own the thread.
(define worker-custodian (make-custodian-at-root))

(define (call-native who entry)
  (define call (new-call))
  (define worker
    (parameterize ([current-custodian worker-custodian])
      (thread #:pool 'own #:keep 'results (lambda () (run entry call)))))
  (match (parameterize-break #f (thread-wait worker))
    [0 (void)]
    [1 (raise-mlpack who "~a" (call-message call))]
    [(raised value) (raise value)]
    [status (raise-mlpack who "the native call returned ~e, expected 0 or 1" status)]))
