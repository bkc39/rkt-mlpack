#lang racket/base

(require (only-in compiler/find-exe find-exe)
         (only-in ffi/unsafe
                  _double
                  _fun
                  _int
                  _int64
                  _pointer
                  _uint
                  get-ffi-obj
                  memcpy
                  ptr-ref
                  ptr-set!)
         mlpack/core
         (only-in mlpack/core/private/array blank-vector host-vector-memory)
         (only-in mlpack/core/private/native call-native define-native load-library most-threads)
         (only-in mlpack/core/private/native-location native-libs-dir)
         (only-in racket/file delete-directory/files make-temporary-directory)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in racket/system system*/exit-code)
         rackunit)

(define-runtime-path exit-during-call "programs/exit-during-call.rkt")

(define-native mlpackrkt-team-size (_fun #:blocking? #t _pointer _pointer -> _int))

(define (team-size)
  (define size (blank-vector 1 'int64))
  (call-native 'team-size (lambda (call) (mlpackrkt-team-size call (host-vector-memory size))))
  (host-vector-ref size 0))

(define usleep (get-ffi-obj "usleep" #f (_fun #:blocking? #t _uint -> _int)))

(define (sleeping seconds)
  (lambda (_call) (usleep (inexact->exact (* seconds 1000000)))))

(define ((refusing message) call)
  (memcpy call 8 message (bytes-length message))
  1)

(test-case "the library reports mlpack's version"
  (check-equal? mlpack-version "4.8.0"))

(test-case "a refused call raises its message under the caller's name"
  (check-exn
   (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) "kmeans-fit: k: too many → 9")))
   (lambda ()
     (call-native 'kmeans-fit (refusing (bytes-append #"k: too many \342\206\222 9" #"\0junk"))))))

(test-case "an exception in the call reaches the caller"
  (check-exn #rx"^no such entry$"
             (lambda () (call-native 'kmeans-fit (lambda (_) (error "no such entry"))))))

(test-case "a status other than 0 and 1 raises a message"
  (check-exn (lambda (e)
               (and (exn:fail:mlpack? e)
                    (equal? (exn-message e) "probe: the native call returned 2, expected 0 or 1")))
             (lambda () (call-native 'probe (lambda (_) 2))))
  (check-exn exn:fail:mlpack? (lambda () (call-native 'probe void))))

;; The macOS library has no OpenMP.
(define (team-for n)
  (if (eq? (system-type 'os*) 'linux) n 1))

(test-case "a call runs on its caller's thread count"
  (check-equal? (team-size) (current-thread-count))
  (define callers
    (for*/list ([_ (in-range 10)]
                [n (in-range 1 5)])
      (thread #:keep 'results
              (lambda ()
                (parameterize ([current-thread-count n])
                  (cons n (team-size)))))))
  (for ([seen (in-list (map thread-wait callers))])
    (check-equal? (cdr seen) (team-for (car seen)))))

(test-case "the library's own refusal raises"
  (check-exn #rx"^team-size: threads: expected at least 1$"
             (lambda ()
               (call-native 'team-size
                            (lambda (call)
                              (ptr-set! call _int64 0)
                              (mlpackrkt-team-size call #f))))))

(test-case "the thread count is a positive integer"
  (check-true (>= (current-thread-count) 1))
  (for ([n (in-list (list 0 -1 1.0 #f (add1 most-threads)))])
    (check-exn #rx"^current-thread-count: expected an exact integer from 1 to [0-9]+, got "
               (lambda () (current-thread-count n)))))

(test-case "the largest thread count runs"
  (parameterize ([current-thread-count most-threads])
    (check-equal? (team-size) (team-for most-threads))))

(test-case "other threads run during a call"
  (define ticks 0)
  (define ticker
    (thread (lambda ()
              (let loop ()
                (sleep 0.01)
                (set! ticks (add1 ticks))
                (loop)))))
  (call-native 'probe (sleeping 0.5))
  (kill-thread ticker)
  (check-true (> ticks 10) (format "~a ticks" ticks)))

(test-case "calls run side by side"
  (define start (current-inexact-milliseconds))
  (for-each thread-wait
            (for/list ([_ (in-range 4)])
              (thread (lambda () (call-native 'probe (sleeping 0.5))))))
  (check-true (< (- (current-inexact-milliseconds) start) 1500)))

(test-case "a break waits for the call to return"
  (define returned? #f)
  (define broken? #f)
  (define caller
    (thread (lambda ()
              (with-handlers ([exn:break? (lambda (_) (set! broken? #t))])
                (call-native 'probe
                             (lambda (call)
                               (define status ((sleeping 0.3) call))
                               (set! returned? #t)
                               status))
                (sleep 10)))))
  (sleep 0.1)
  (break-thread caller)
  (thread-wait caller)
  (check-true returned?)
  (check-true broken?))

(define (check-array-outlives stop)
  (define custodian (make-custodian))
  (define started (make-semaphore))
  (define returned (make-semaphore))
  (define held #f)
  (define caller
    (parameterize ([current-custodian custodian])
      (thread (lambda ()
                (define memory (host-vector-memory (blank-vector 1000 'float64)))
                (set! held (make-weak-box memory))
                (call-native 'probe
                             (lambda (call)
                               (ptr-ref memory _double)
                               (semaphore-post started)
                               (begin0 ((sleeping 1) call)
                                 (semaphore-post returned))))))))
  (semaphore-wait started)
  (stop custodian caller)
  (thread-wait caller)
  (collect-garbage)
  (check-false (semaphore-try-wait? returned))
  (check-not-false (weak-box-value held))
  (check-not-false (sync/timeout 10 returned)))

(test-case "stopping a caller does not wait for the call or free its arrays"
  (check-array-outlives (lambda (custodian _) (custodian-shutdown-all custodian)))
  (check-array-outlives (lambda (_ caller) (kill-thread caller))))

(test-case "Racket exits during a call"
  (define racket (find-exe))
  (define start (current-inexact-milliseconds))
  (check-equal? (system*/exit-code racket exit-during-call) 7)
  (check-true (< (- (current-inexact-milliseconds) start) 30000)))

(test-case "a library without an entry is stale"
  (check-exn #rx"^mlpack: libmlpackrkt is stale: it has no mlpackrkt-no-such-entry"
             (lambda ()
               (define-native mlpackrkt-no-such-entry (_fun -> _int64))
               (mlpackrkt-no-such-entry))))

(define (call-without-override thunk)
  (parameterize ([current-environment-variables
                  (environment-variables-copy (current-environment-variables))])
    (putenv "MLPACK_NATIVE_LIB_PATH" "")
    (thunk)))

(define (installed-libs-dir package)
  (with-handlers ([exn:fail:filesystem:missing-module? (lambda (_) #f)])
    (simplify-path (dynamic-require package 'native-libs-dir))))

(define (check-found-in platform package)
  (define dir (installed-libs-dir package))
  (if dir
      (check-equal? (native-libs-dir platform) dir)
      (check-exn (regexp (format "^mlpack: libmlpackrkt is not installed\n.*`raco pkg install ~a`"
                                 package))
                 (lambda () (native-libs-dir platform)))))

(test-case "the library is in the platform's package, unless a variable names another directory"
  (call-without-override (lambda ()
                           (check-found-in "x86_64-linux" 'mlpack-x86_64-linux)
                           (check-found-in "x86_64-linux-natipkg" 'mlpack-x86_64-linux)
                           (check-found-in "aarch64-macosx" 'mlpack-aarch64-macosx)
                           (check-found-in "aarch64-darwin" 'mlpack-aarch64-macosx)
                           (putenv "MLPACK_NATIVE_LIB_PATH" "/opt/mlpack")
                           (check-equal? (native-libs-dir) (string->path "/opt/mlpack/lib")))))

(test-case "a platform without a library says so"
  (call-without-override
   (lambda ()
     (check-exn
      #rx"^mlpack: libmlpackrkt is not installed\n  mlpack has no library for riscv64-linux; "
      (lambda () (native-libs-dir "riscv64-linux"))))))

(test-case "a missing, broken or stale library says what to do"
  (define dir (make-temporary-directory))
  (check-exn #rx"^mlpack: libmlpackrkt would not load\n  looked in: .*`raco pkg update mlpack-"
             (lambda () (load-library dir)))
  (for ([name (in-list '("libmlpackrkt.so" "libmlpackrkt.dylib"))])
    (call-with-output-file (build-path dir name) (lambda (out) (write-string "junk" out))))
  (check-exn #rx"^mlpack: libmlpackrkt would not load" (lambda () (load-library dir)))
  (delete-directory/files dir)
  (check-exn #rx"^mlpack: libmlpackrkt is stale: it has ABI version 1, expected 99"
             (lambda () (load-library (native-libs-dir) #:expecting 99))))
