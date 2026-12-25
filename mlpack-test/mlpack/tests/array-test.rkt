#lang racket/base

(require (only-in ffi/unsafe _fun _int _intptr _list _pointer _size _ssize cast ffi-lib get-ffi-obj)
         mlpack/core
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-memory
                  host-vector-memory)
         (only-in racket/flonum flvector make-flvector)
         (only-in racket/match match-define)
         (only-in racket/math nan?)
         rackunit)

(define (refused message thunk)
  (check-exn (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) message))) thunk message))

(test-case "a matrix returns the rows it was made from"
  (define m (list*->host-matrix '((1 1/2 -3.5) (4 5 1e300))))
  (check-equal? (host-matrix-rows m) 2)
  (check-equal? (host-matrix-cols m) 3)
  (check-equal? (host-matrix->list* m) '((1.0 0.5 -3.5) (4.0 5.0 1e300)))
  (check-equal? (host-matrix-ref m 1 0) 4.0)
  (check-equal? (host-matrix->flvector m) (flvector 1.0 0.5 -3.5 4.0 5.0 1e300)))

(test-case "a flvector holds a matrix row by row"
  (define m (flvector->host-matrix (flvector 1.0 2.0 3.0 4.0 5.0 6.0) 3 2))
  (check-equal? (host-matrix->list* m) '((1.0 2.0) (3.0 4.0) (5.0 6.0))))

(test-case "a matrix keeps infinities and NaN"
  (define m (list*->host-matrix '((+inf.0 -inf.0 +nan.0))))
  (check-equal? (host-matrix-ref m 0 0) +inf.0)
  (check-equal? (host-matrix-ref m 0 1) -inf.0)
  (check-true (nan? (host-matrix-ref m 0 2))))

(test-case "a vector of exact integers is int64, any other is float64"
  (define labels (list->host-vector (list 3 -1 (sub1 (expt 2 63)) (- (expt 2 63)))))
  (check-equal? (host-vector-dtype labels) 'int64)
  (check-equal? (host-vector->list labels) (list 3 -1 (sub1 (expt 2 63)) (- (expt 2 63))))
  (check-equal? (host-vector-ref labels 1) -1)
  (define weights (list->host-vector '(1 2.5)))
  (check-equal? (host-vector-dtype weights) 'float64)
  (check-equal? (host-vector->list weights) '(1.0 2.5))
  (check-equal? (host-vector->list (list->host-vector '(1 2) #:dtype 'float64)) '(1.0 2.0))
  (check-equal? (host-vector->flvector weights) (flvector 1.0 2.5))
  (check-equal? (host-vector->list (flvector->host-vector (flvector 0.5))) '(0.5)))

(test-case "a vector can be empty"
  (define v (list->host-vector '()))
  (check-equal? (host-vector-length v) 0)
  (check-equal? (host-vector-dtype v) 'float64)
  (check-equal? (host-vector->list v) '()))

(test-case "arrays keep their values through garbage collections"
  (define rows
    (for/list ([i (in-range 200)])
      (for/list ([j (in-range 50)])
        (exact->inexact (+ (* 50 i) j)))))
  (define matrices
    (for/list ([_ (in-range 20)])
      (list*->host-matrix rows)))
  (define (addresses)
    (for/list ([m (in-list matrices)])
      (cast (host-matrix-memory m) _pointer _intptr)))
  (define before (addresses))
  (collect-garbage)
  (check-equal? (addresses) before)
  (for ([m (in-list matrices)])
    (check-equal? (host-matrix->list* m) rows)))

(define (address memory)
  (cast memory _pointer _intptr))

(define (moves-at-first-collection make memory)
  (define shifts
    (for/list ([_ (in-range 5)])
      (collect-garbage 'minor)
      (define array (make))
      (define before (address (memory array)))
      (collect-garbage 'minor)
      (- (address (memory array)) before)))
  (filter (lambda (shift) (not (zero? shift))) shifts))

(test-case "a fresh large matrix keeps its address over its first collection"
  (for ([elements (in-list '(262142 524288))])
    (check-equal? (moves-at-first-collection (lambda () (blank-matrix elements 1)) host-matrix-memory)
                  '()
                  (format "~a elements" elements))))

(test-case "a fresh large vector keeps its address over its first collection"
  (for ([elements (in-list '(262142 524288))])
    (check-equal? (moves-at-first-collection (lambda () (blank-vector elements 'int64))
                                             host-vector-memory)
                  '()
                  (format "~a elements" elements))))

(test-case "a large matrix copied from a flvector keeps its address over its first collection"
  (define xs (make-flvector 300000 1.0))
  (check-equal? (moves-at-first-collection (lambda () (flvector->host-matrix xs 150000 2))
                                           host-matrix-memory)
                '()))

(define libc (ffi-lib #f))
(define AF_UNIX 1)
(define SOCK_STREAM 1)
(define MSG_WAITALL
  (case (system-type 'os*)
    [(macosx) #x40]
    [else #x100]))
(define socketpair
  (get-ffi-obj "socketpair"
               libc
               (_fun (_int = AF_UNIX) (_int = SOCK_STREAM) (_int = 0) (ends : (_list o _int 2))
                     -> (status : _int)
                     -> (and (zero? status) ends))))
(define receive-all-while-racket-runs
  (get-ffi-obj "recv" libc (_fun #:blocking? #t _int _pointer _size (_int = MSG_WAITALL) -> _ssize)))
(define write-now (get-ffi-obj "write" libc (_fun _int _pointer _size -> _ssize)))
(define close (get-ffi-obj "close" libc (_fun _int -> _int)))

(define (send x out)
  (write-now out (real->floating-point-bytes x 8) 8))

(define (comes-true? done?)
  (define deadline (+ (current-inexact-monotonic-milliseconds) 30000))
  (let wait ()
    (cond
      [(done?) #t]
      [(> (current-inexact-monotonic-milliseconds) deadline) #f]
      [else
       (sleep 0.001)
       (wait)])))

;; The call asks for more than it is sent, so it returns only once `out` is closed.
(define (call-while-receiving memory size proc)
  (match-define (list in out) (socketpair))
  (define receiver
    (thread #:pool 'own #:keep 'results (lambda () (receive-all-while-racket-runs in memory size))))
  (dynamic-wind void
                (lambda () (proc out))
                (lambda ()
                  (close out)
                  (thread-wait receiver)
                  (close in)))
  (thread-wait receiver))

(test-case "what a foreign call writes into a fresh large matrix during a collection arrives"
  (define elements 300000)
  (for ([sent (in-list '(1.5 2.5 3.5 4.5 5.5))])
    (collect-garbage 'minor)
    (define m (blank-matrix elements 1))
    (define (collect-between-sends out)
      (send sent out)
      (check-true (comes-true? (lambda () (= (host-matrix-ref m 0 0) sent))) "the call has started")
      (collect-garbage 'minor)
      (send (- sent) out))
    (check-equal? (call-while-receiving (host-matrix-memory m) (* 8 elements) collect-between-sends)
                  16)
    (check-equal? (list (host-matrix-ref m 0 0) (host-matrix-ref m 1 0)) (list sent (- sent)))))

(test-case "a blank array holds zeros"
  (for ([_ (in-range 100)])
    (check-equal? (host-vector->list (blank-vector 5 'int64)) '(0 0 0 0 0))
    (check-equal? (host-matrix->list* (blank-matrix 1 3)) '((0.0 0.0 0.0)))))

(test-case "an array prints its type, shape and values"
  (check-equal? (format "~a" (list*->host-matrix '((1 2) (10 4))))
                "#<host-matrix float64[2×2]\n [[ 1.0  2.0]\n  [10.0  4.0]]>")
  (check-equal? (format "~a" (list*->host-matrix '((1 2)))) "#<host-matrix float64[1×2] [[1.0 2.0]]>")
  (check-equal? (format "~a" (list->host-vector '(0 1 1))) "#<host-vector int64[3] [0 1 1]>")
  (check-equal? (format "~a" (list->host-vector (build-list 100 values)))
                "#<host-vector int64[100] [ 0  1  2 ... 97 98 99]>"))

(test-case "an array refuses what it cannot hold"
  (refused "list*->host-matrix: row 1 has length 1, but row 0 has length 2"
           (lambda () (list*->host-matrix '((1 2) (3)))))
  (refused "list*->host-matrix: expected a real number at row 0, column 1, got 'a"
           (lambda () (list*->host-matrix '((1 a)))))
  (for ([rows (in-list '(() (()) (1 2) ((1) 2) 5))])
    (check-exn exn:fail:mlpack? (lambda () (list*->host-matrix rows))))
  (check-exn #rx"at index 1 does not fit a float64"
             (lambda () (list->host-vector (list 1.0 (expt 10 400)))))
  (refused "list->host-vector: expected an exact 64-bit integer at index 0, got 9223372036854775808"
           (lambda () (list->host-vector (list (expt 2 63)))))
  (for ([xs (in-list '((1) ()))])
    (refused "list->host-vector: expected a dtype of float64 or int64, got 'float32"
             (lambda () (list->host-vector xs #:dtype 'float32))))
  (refused "flvector->host-matrix: cannot shape 3 elements into 2×2"
           (lambda () (flvector->host-matrix (flvector 1.0 2.0 3.0) 2 2)))
  (refused "host-vector->flvector: expected a float64 vector, got int64"
           (lambda () (host-vector->flvector (list->host-vector '(1)))))
  (refused "host-matrix-ref: expected a column from 0 to 1, got 2"
           (lambda () (host-matrix-ref (list*->host-matrix '((1 2))) 0 2)))
  (refused "host-vector-ref: expected an index from 0 to 0, got -1"
           (lambda () (host-vector-ref (list->host-vector '(1)) -1))))

(test-case "a conversion names itself when its argument has the wrong type"
  (refused "list->host-vector: expected a list, got 5" (lambda () (list->host-vector 5)))
  (refused "list->host-vector: expected a list, got '(1 . 2)"
           (lambda () (list->host-vector '(1 . 2))))
  (refused "flvector->host-vector: expected a flvector, got '(1.0)"
           (lambda () (flvector->host-vector '(1.0))))
  (refused "flvector->host-matrix: expected a flvector, got '(1.0)"
           (lambda () (flvector->host-matrix '(1.0) 1 1)))
  (refused "host-matrix-ref: expected a host-matrix, got 5" (lambda () (host-matrix-ref 5 0 0)))
  (refused "host-matrix->list*: expected a host-matrix, got 5" (lambda () (host-matrix->list* 5)))
  (refused "host-matrix->flvector: expected a host-matrix, got 5"
           (lambda () (host-matrix->flvector 5)))
  (refused "host-vector-ref: expected a host-vector, got 5" (lambda () (host-vector-ref 5 0)))
  (refused "host-vector->list: expected a host-vector, got 5" (lambda () (host-vector->list 5)))
  (refused "host-vector->flvector: expected a host-vector, got 5"
           (lambda () (host-vector->flvector 5))))
