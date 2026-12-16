#lang racket/base

(require (only-in ffi/unsafe _fun _int _uint get-ffi-obj)
         (only-in mlpack/core/private/native call-native))

(module+ main
  (define usleep (get-ffi-obj "usleep" #f (_fun #:blocking? #t _uint -> _int)))
  (define started (make-semaphore))
  (void (thread (lambda ()
                  (call-native 'probe
                               (lambda (_)
                                 (semaphore-post started)
                                 (usleep 60000000))))))
  (semaphore-wait started)
  (sleep 0.1)
  (exit 7))
