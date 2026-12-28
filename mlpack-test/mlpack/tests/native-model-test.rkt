#lang racket/base

(require (only-in ffi/unsafe _intptr _pointer cast ptr-set! void/reference-sink)
         mlpack/core
         (only-in mlpack/core/private/native-model
                  call-with-native-model
                  fit-native-model
                  native-model-pointer)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" settled-memory-use wait-for))

(define (address pointer)
  (and pointer (cast pointer _pointer _intptr)))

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

(test-case "a size known only after the fit counts from then on"
  (define base (settled-memory-use))
  (define model
    (fit-native-model 'probe void 0 (writing 16) #:bytes-after (lambda () (* 32 1024 1024))))
  (check >= (- (settled-memory-use) base) (* 31 1024 1024))
  (void/reference-sink model))

(test-case "a fit that fails is never sized"
  (define sized? #f)
  (check-exn #rx"^probe: "
             (lambda ()
               (fit-native-model 'probe
                                 void
                                 0
                                 (lambda (_call _cell) 1)
                                 #:bytes-after (lambda ()
                                                 (set! sized? #t)
                                                 1000))))
  (check-false sized?))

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

(define ((last-use use))
  (values (lambda () 'done) use))

(define (recording)
  (define freed '())
  (values (lambda () freed) (lambda (pointer) (set! freed (cons (address pointer) freed)))))

(test-case "a model is freed by the time its last use returns"
  (define-values (freed free) (recording))
  (define seen #f)
  (define (use _call pointer)
    (set! seen (address pointer))
    0)
  (check-equal? (call-with-native-model 'probe free (writing 48) (last-use use)) 'done)
  (check-equal? seen 48)
  (check-equal? (filter values (freed)) '(48)))

(test-case "a last use that fails reaches the caller, and the model is freed once"
  (for ([use (list (lambda (_call _pointer) (error 'inner "broke")) (lambda (_call _pointer) 1))]
        [message (list #rx"^inner: broke" #rx"^probe: ")])
    (define-values (freed free) (recording))
    (check-exn message (lambda () (call-with-native-model 'probe free (writing 48) (last-use use))))
    (check-equal? (filter values (freed)) '(48))
    (check-true (wait-for (lambda () (equal? (freed) '(#f 48)))))))

(test-case "a result is made after the last use, and not when that fails"
  (for ([row (in-list '((0 (use make)) (1 (use))))])
    (match-define (list status expected) row)
    (define-values (freed free) (recording))
    (define steps '())
    (define (step! name)
      (set! steps (cons name steps)))
    (define (prepare)
      (values (lambda () (step! 'make))
              (lambda (_call _pointer)
                (step! 'use)
                status)))
    (with-handlers ([exn:fail:mlpack? void])
      (call-with-native-model 'probe free (writing 48) prepare))
    (check-equal? (reverse steps) expected)
    (check-equal? (filter values (freed)) '(48))))

(test-case "a result that is refused as it is made reaches the caller, and the model is freed once"
  (define-values (freed free) (recording))
  (define (prepare)
    (values (lambda () (error 'inner "refused")) (lambda (_call _pointer) 0)))
  (check-exn #rx"^inner: refused"
             (lambda () (call-with-native-model 'probe free (writing 48) prepare)))
  (check-equal? (filter values (freed)) '(48))
  (check-true (wait-for (lambda () (equal? (freed) '(#f 48))))))

(test-case "a model whose caller is killed before its last use is freed"
  (define-values (freed free) (recording))
  (define started (make-semaphore))
  (define (prepare)
    (semaphore-post started)
    (semaphore-wait (make-semaphore)))
  (let ([caller (thread (lambda () (call-with-native-model 'probe free (writing 48) prepare)))])
    (semaphore-wait started)
    (kill-thread caller))
  (check-true (wait-for (lambda () (equal? (freed) '(48))))))

(test-case "a model whose caller is killed during its last use is freed once, after it"
  (define-values (freed free) (recording))
  (define started (make-semaphore))
  (define finish (make-semaphore))
  (define (use _call _pointer)
    (semaphore-post started)
    (semaphore-wait finish)
    0)
  (let ([caller (thread (lambda ()
                          (call-with-native-model 'probe free (writing 48) (last-use use))))])
    (semaphore-wait started)
    (kill-thread caller))
  (for ([_ (in-range 10)])
    (collect-garbage)
    (sleep 0.05))
  (check-equal? (freed) '())
  (semaphore-post finish)
  (check-true (wait-for (lambda () (equal? (freed) '(#f 48))))))

(test-case "a model whose caller is killed as it is freed is freed once"
  (define-values (freed record) (recording))
  (define freeing (make-semaphore))
  (define finish (make-semaphore))
  (define (free pointer)
    (record pointer)
    (when pointer
      (semaphore-post freeing)
      (semaphore-wait finish)))
  (let ([caller (thread (lambda ()
                          (call-with-native-model 'probe
                                                  free
                                                  (writing 48)
                                                  (last-use (lambda (_call _pointer) 0)))))])
    (semaphore-wait freeing)
    (kill-thread caller))
  (semaphore-post finish)
  (check-true (wait-for (lambda () (= (length (freed)) 2))))
  (check-equal? (freed) '(#f 48)))
