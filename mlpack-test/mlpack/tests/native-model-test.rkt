#lang racket/base

(require (only-in ffi/unsafe _intptr _pointer cast ptr-set!)
         mlpack/core
         (only-in mlpack/core/private/native-model
                  call-with-native-model
                  fit-native-model
                  native-model-pointer)
         rackunit)

(define (address pointer)
  (and pointer (cast pointer _pointer _intptr)))

(define (wait-for done?)
  (for/or ([_ (in-range 100)])
    (collect-garbage)
    (sleep 0.05)
    (done?)))

(define ((writing number) _call cell)
  (ptr-set! cell _intptr number)
  0)

(test-case "a model is freed once, when nothing refers to it"
  (define freed '())
  (define (free pointer)
    (set! freed (cons (address pointer) freed)))
  (define kept (fit-native-model 'probe free 1000 (writing 4096)))
  (for ([i (in-range 1 11)])
    (fit-native-model 'probe free 1000 (writing (* 16 i))))
  (check-true (wait-for (lambda () (= (length freed) 10))))
  (check-equal? (sort freed <) (build-list 10 (lambda (i) (* 16 (add1 i)))))
  (check-equal? (address (native-model-pointer kept)) 4096))

(test-case "a fit that fails has nothing to free"
  (define freed '())
  (check-exn #rx"^probe: "
             (lambda ()
               (fit-native-model 'probe
                                 (lambda (pointer) (set! freed (cons pointer freed)))
                                 1000
                                 (lambda (_call _cell) 1))))
  (check-true (wait-for (lambda () (pair? freed))))
  (check-equal? freed '(#f)))

(test-case "models of many megabytes do not pile up"
  (define live 0)
  (define most 0)
  (define (free _)
    (set! live (sub1 live)))
  (for ([_ (in-range 500)])
    (fit-native-model 'probe free (* 64 1024 1024) (writing 16))
    (set! live (add1 live))
    (set! most (max most live)))
  (check-true (< most 100) (format "~a at once" most)))

(test-case "a model whose caller was killed during the fit is freed"
  (define freed #f)
  (define started (make-semaphore))
  (define finish (make-semaphore))
  (define (fit)
    (fit-native-model 'probe
                      (lambda (pointer) (set! freed (address pointer)))
                      1000
                      (lambda (call cell)
                        (semaphore-post started)
                        (semaphore-wait finish)
                        ((writing 32) call cell))))
  ;; A dead thread keeps what it held for as long as something refers to it.
  (let ([caller (thread (lambda () (fit)))])
    (semaphore-wait started)
    (kill-thread caller))
  (collect-garbage)
  (sleep 0.1)
  (check-false freed)
  (semaphore-post finish)
  (check-true (wait-for (lambda () (equal? freed 32)))))

(test-case "a model whose user is killed as it is freed is freed once"
  (define freed '())
  (define (free pointer)
    (set! freed (cons (address pointer) freed))
    (when pointer
      (kill-thread (current-thread))))
  (thread-wait (thread (lambda () (call-with-native-model 'probe free (writing 48) void))))
  (check-true (wait-for (lambda () (= (length freed) 2))))
  (check-equal? freed '(#f 48)))
