#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _uint get-ffi-obj memcpy ptr-ref)
         mlpack/core
         (only-in mlpack/core/private/native call-native load-library native-libs-dir)
         (only-in racket/file delete-directory/files make-temporary-directory)
         rackunit)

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

(test-case "the call carries the thread count"
  (define (threads-seen)
    (define seen #f)
    (call-native 'probe
                 (lambda (call)
                   (set! seen (ptr-ref call _int64))
                   0))
    seen)
  (check-equal? (threads-seen) (current-thread-count))
  (parameterize ([current-thread-count 3])
    (check-equal? (threads-seen) 3)))

(test-case "the thread count is a positive integer"
  (check-true (>= (current-thread-count) 1))
  (for ([n (in-list '(0 -1 1.0 #f 4097))])
    (check-exn #rx"^current-thread-count: expected an exact integer from 1 to 4096, got "
               (lambda () (current-thread-count n)))))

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

(test-case "a call whose thread is killed raises"
  (define custodian (make-custodian))
  (thread (lambda ()
            (sleep 0.1)
            (custodian-shutdown-all custodian)))
  (check-exn #rx"^probe: the thread running it was killed"
             (lambda ()
               (parameterize ([current-custodian custodian])
                 (call-native 'probe (sleeping 0.3))))))

(test-case "a missing, broken or stale library says what to do"
  (define dir (make-temporary-directory))
  (check-exn #rx"^mlpack: libmlpackrkt is not staged" (lambda () (load-library dir)))
  (for ([name (in-list '("libmlpackrkt.so" "libmlpackrkt.dylib"))])
    (call-with-output-file (build-path dir name) (lambda (out) (write-string "junk" out))))
  (check-exn #rx"^mlpack: libmlpackrkt is staged but would not load" (lambda () (load-library dir)))
  (delete-directory/files dir)
  (check-exn #rx"^mlpack: libmlpackrkt is stale: it has ABI version 1, expected 99"
             (lambda () (load-library native-libs-dir #:expecting 99))))
