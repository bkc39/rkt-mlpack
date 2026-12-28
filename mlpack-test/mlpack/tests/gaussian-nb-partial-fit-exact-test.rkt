#lang racket/base

(require (only-in racket/list append* first make-list range split-at)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" cycle)
         (only-in "private/nb-batches.rkt"
                  check-exact
                  fields-of
                  fit-batches
                  noise-rows
                  random-ends
                  random-weights))

(define (check-stream xs
                      size
                      #:first [first-size (max 2 size)]
                      #:weights [weights #f]
                      #:tolerance [tolerance 1e-13])
  (define n (length xs))
  (define rows (map list xs))
  (define y (make-list n 'a))
  (check-exact (fit-batches rows y (append (range first-size n size) (list n)) #:weights weights)
               rows
               y
               #:weights weights
               #:tolerance tolerance))

;; The first value, the step from row to row and the number of rows: ramps of a deviation of
;; 1, then Unix times 1 ms and 1 µs apart.
(define ordered-streams
  `((0.0 ,(/ 3.4641 20000) 20000) (1e3 ,(/ 3.4641 20000) 20000)
                                  (1e6 ,(/ 3.4641 20000) 20000)
                                  (1.7e9 ,(/ 3.4641 20000) 20000)
                                  (1.7e9 1e-3 20000)
                                  (1.7e9 1e-6 40000)))

(test-case "rows in order leave their exact mean and variance, one by one and in batches"
  (for* ([stream (in-list ordered-streams)]
         [size (in-list '(1 10 1000))])
    (match-define (list start step n) stream)
    (with-check-info (['stream stream] ['size size])
                     (check-stream (for/list ([k (in-range n)])
                                     (+ start (* step k)))
                                   size))))

(define offsets '(0.0 1e3 1e6 1.7e9))

(test-case "any split of the rows gives the exact means and variances"
  (define y (cycle 600 'a 'b 'c))
  (for* ([offset (in-list offsets)]
         [weights (in-list (list #f (random-weights 600 1)))])
    (define rows (noise-rows 600 3 #:offset offset))
    (for ([ends (in-list (list* '(600)
                                (range 60 601 60)
                                (range 6 601)
                                (for/list ([seed (in-range 5)])
                                  (random-ends 600 seed))))])
      (with-check-info
       (['offset offset] ['ends ends])
       (check-exact (fit-batches rows y ends #:weights weights) rows y #:weights weights)))))

;; The weight of the heavy rows, and a tolerance over four times the error measured: a
;; variance that is one double loses up to half a last place at each light row.
(define heavy-weights '((1e10 1e-13) (1e13 1.5e-13) (3e15 3.5e-12) (1e17 1e-12)))

(test-case "20,000 light rows after four heavy ones, one by one, leave the exact mean"
  (define xs (append* (noise-rows 20004 1 #:offset 1.7e9)))
  (for ([row (in-list heavy-weights)])
    (match-define (list heavy tolerance) row)
    (with-check-info (['heavy heavy])
                     (check-stream xs
                                   1
                                   #:first 4
                                   #:weights (append (make-list 4 heavy) (make-list 20000 1.0))
                                   #:tolerance tolerance))))

(define (next-after x)
  (define bits (integer-bytes->integer (real->floating-point-bytes x 8) #t))
  (floating-point-bytes->real (integer->integer-bytes (add1 bits) 8 #t)))

(test-case "a column of two neighbouring doubles has its exact mean and variance"
  (define picks (append* (noise-rows 19998 1 #:seed 2)))
  (for ([base (in-list '(0.3 1.5 1.7e9))])
    (define next (next-after base))
    (with-check-info
     (['base base])
     (check-stream (list* base next (map (lambda (pick) (if (< pick 0.5) base next)) picks))
                   1
                   #:tolerance 4.5e-14))))

(test-case "two batches in either order give the same bits"
  (define y (make-list 20 'a))
  (define (merged . batches)
    (match-define (list rows weights) (apply map list batches))
    (fields-of
     (fit-batches (append* rows) y (list (length (first rows)) 20) #:weights (append* weights))))
  (for* ([offset (in-list offsets)]
         [seed (in-range 40)]
         [size (in-list '(2 6 10 11 18))]
         [weights (in-list (list (make-list 20 1.0) (random-weights 20 seed)))])
    (define-values (some-rows other-rows)
      (split-at (noise-rows 20 2 #:seed (add1 seed) #:offset offset) size))
    (define-values (some-weights other-weights) (split-at weights size))
    (define some (list some-rows some-weights))
    (define others (list other-rows other-weights))
    (with-check-info (['offset offset] ['seed seed] ['size size])
                     (check-equal? (merged some others) (merged others some)))))
