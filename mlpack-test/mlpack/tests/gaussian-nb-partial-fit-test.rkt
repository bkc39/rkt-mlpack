#lang racket/base

(require mlpack
         (only-in mlpack/core/private/native most-threads)
         mlpack/extras
         (only-in racket/list append* first last make-list range remove-duplicates shuffle take)
         (only-in racket/match match match-define)
         rackunit
         (only-in "private/laws.rkt" check-threads-agree cycle floats noise settled-memory-use)
         (only-in "private/model-laws.rkt" check-reloaded reloaded)
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/nb-batches.rkt"
                  batch-fits
                  check-same-fit
                  column
                  exact-statistics
                  exact-variance
                  fields
                  fields-counts
                  fields-epsilon
                  fields-of
                  fields-priors
                  fields-raw-var
                  fields-theta
                  fields-var-smoothing
                  fit-batches
                  fit-rows)
         (only-in "private/twin.rkt" check-relative))

(define (seeded seed draw)
  (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
    (random-seed seed)
    (draw)))

(define (noise-rows rows cols #:seed [seed 1] #:offset [offset 0.0])
  (for/list ([row (in-list (host-matrix->list* (noise rows cols #:seed seed)))])
    (map (lambda (x) (+ offset x)) row)))

(define (random-weights n seed)
  (seeded seed
          (lambda ()
            (for/list ([_ (in-range n)])
              (+ 0.1 (random))))))

(define offsets '(0.0 1e3 1e6 1.7e9))

(define (random-ends rows seed)
  (define (draw)
    (for/list ([_ (in-range (add1 (random 40)))])
      (+ 2 (random (- rows 2)))))
  (append (sort (remove-duplicates (seeded seed draw)) <) (list rows)))

(define three (cycle 600 'a 'b 'c))
(define one-by-one (range 2 601))

(test-case "any split of the rows gives the fit of all of them"
  (for ([offset (in-list offsets)])
    (define rows (noise-rows 600 3 #:offset offset))
    (define whole (fit-rows rows three))
    (for ([ends (in-list (list* '(600)
                                '(300 600)
                                (range 60 601 60)
                                one-by-one
                                (for/list ([seed (in-range 20)])
                                  (random-ends 600 seed))))])
      (with-check-info (['offset offset] ['ends ends])
                       (check-same-fit (fit-batches rows three ends) whole)))))

(define (ordered-rows rows offset)
  (for/list ([k (in-range rows)])
    (list (+ offset (/ k 100.0)))))

;; An offset, a number of rows, and a tolerance over four times the error measured.
(define ordered-streams
  '((0.0 600 5e-15) (1.0 600 1.6e-14)
                    (1e3 600 1.5e-12)
                    (1e6 600 1.6e-9)
                    (1e6 5000 1.3e-9)
                    (1.7e9 600 4.3e-6)))

(test-case "rows in order, one by one, give the fit of all of them"
  (for ([stream (in-list ordered-streams)])
    (match-define (list offset n tolerance) stream)
    (define rows (ordered-rows n offset))
    (define y (make-list n 'a))
    (with-check-info (['offset offset] ['rows n])
                     (check-same-fit (fit-batches rows y (range 2 (add1 n)))
                                     (fit-rows rows y)
                                     #:tolerance tolerance))))

(test-case "after every batch the answer is the fit of the rows so far"
  (define rows (noise-rows 60 3))
  (for ([y (in-list (list (append (make-list 20 'pear) (make-list 20 'fig) (make-list 20 'lime))
                          (append (make-list 20 2) (make-list 20 10) (make-list 20 -1))
                          (cycle 60 "b" "c" "a")))])
    (define ends '(7 14 21 28 39 40 41 60))
    (for ([got (in-list (batch-fits rows y ends))]
          [end (in-list ends)])
      (with-check-info (['end end]) (check-same-fit got (fit-rows (take rows end) (take y end)))))))

(define (whole-numbers rows cols)
  (for/list ([row (in-list (noise-rows rows cols))])
    (map (lambda (x) (floor (* 100 x))) row)))

(test-case "whole numbers in batches of powers of two give every bit of the one fit"
  (define rows (whole-numbers 64 3))
  (define y (cycle 64 'a 'b))
  (define want (fields-of (fit-rows rows y)))
  (for ([ends (in-list '((64) (32 64) (16 32 64) (8 16 32 64) (4 8 16 32 64)))])
    (check-equal? (fields-of (fit-batches rows y ends)) want)))

(test-case "a fit made by gaussian-nb-fit goes on, and a saved one goes on to the same bits"
  (for ([offset (in-list offsets)])
    (define rows (noise-rows 600 3 #:offset offset))
    (define start (fit-batches (take rows 90) (take three 90) '(90)))
    (define (continued from)
      (fit-batches (list-tail rows 90) (list-tail three 90) '(1 100 510) #:after from))
    (for ([from (in-list (list start (fit-rows (take rows 90) (take three 90))))])
      (define got (continued from))
      (check-same-fit got (fit-rows rows three))
      (check-equal? (fields-of (continued (reloaded from))) (fields-of got)))))

(define (check-constant fitted constant)
  (match-define (fields _ _ theta _ raw-var epsilon _ _) (fields-of fitted))
  (check-equal? (map first theta) (map (lambda (_) constant) theta))
  (check-equal? (map first raw-var) (map (lambda (_) 0.0) raw-var))
  (check-equal? (map first (->data (gaussian-nb-result-var fitted)))
                (map (lambda (_) epsilon) raw-var)))

(test-case "a constant column has a variance of 0 and its own mean in every split"
  (for ([constant (in-list '(0.1 5.0 1.7e9 1e150))])
    (define rows (map (lambda (row) (cons constant row)) (noise-rows 60 1)))
    (define y (cycle 60 'a 'b))
    (for* ([ends (in-list
                  (list* '(60) (range 3 61) (map (lambda (seed) (random-ends 60 seed)) (range 20))))]
           [weights (in-list (list #f (random-weights 60 1) (random-weights 60 2)))])
      (with-check-info (['constant constant] ['ends ends])
                       (check-constant (fit-batches rows y ends #:weights weights) constant)))))

(test-case "a constant column of 20,000 weighted rows has a variance of 0"
  (for ([constant (in-list '(0.1 1.7e9))])
    (define rows (map (lambda (row) (cons constant row)) (noise-rows 20000 1)))
    (check-constant
     (fit-batches rows (cycle 20000 'a 'b) '(9000 20000) #:weights (random-weights 20000 3))
     constant)))

(define (check-exact-epsilon rows ends)
  (define y (cycle (length rows) 'a 'b))
  (define columns (apply map list rows))
  (define largest (apply max (map exact-variance columns)))
  (define magnitude (apply max (map abs (first columns))))
  (check-relative (list (gaussian-nb-result-epsilon (fit-batches rows y ends)))
                  (list (* 1e-9 (real->double-flonum largest)))
                  (+ 1e-13 (* 1e-15 (/ magnitude (sqrt largest))))))

(test-case "epsilon is a share of the exact variance of all rows, whatever the last batch holds"
  (for ([offset (in-list offsets)])
    (define rows (noise-rows 61 2 #:offset offset))
    (check-exact-epsilon rows '(60 61))
    (check-exact-epsilon (append (map (lambda (row)
                                        (map (lambda (x) (+ offset (* 100 (- x offset)))) row))
                                      (take rows 30))
                                 (list-tail rows 30))
                         '(30 61))))

(test-case "the order of the batches does not matter"
  (define rows (noise-rows 600 3 #:offset 1e3))
  (define whole (fit-rows rows three))
  (define batches
    (for/list ([start (in-range 0 600 50)])
      (list (take (list-tail rows start) 50) (take (list-tail three start) 50))))
  (for ([seed (in-range 10)])
    (match-define (list moved moved-y) (apply map list (seeded seed (lambda () (shuffle batches)))))
    (check-same-fit (fit-batches (append* moved) (append* moved-y) (range 50 601 50)) whole)))

(test-case "threads change no bit, alone or side by side"
  (define rows (noise-rows 4000 5))
  (define y (cycle 4000 0 1 2 3 4))
  (define many (min 8 most-threads))
  (for ([threads (in-list (list (list many) (list 1 many)))])
    (check-threads-agree (lambda () (fields-of (fit-batches rows y '(1000 1001 4000))))
                         #:check check-equal?
                         #:threads threads)))

(define (repeated xs weights)
  (append* (map (lambda (x weight) (make-list weight x)) xs weights)))

(test-case "a whole weight repeats a row"
  (define y (cycle 60 'a 'b))
  (for ([seed (in-range 50)])
    (define rows (noise-rows 60 2 #:seed (add1 seed)))
    (define weights
      (seeded seed
              (lambda ()
                (for/list ([_ (in-range 60)])
                  (random 4)))))
    (check-same-fit (fit-batches rows y '(20 33 60) #:weights weights)
                    (fit-rows (repeated rows weights) (repeated y weights)))))

(test-case "weights of 1 give the bits of no weights"
  (define rows (noise-rows 60 3))
  (define y (cycle 60 'a 'b 'c))
  (for* ([ends (in-list '((60) (10 11 60)))]
         [one (in-list '(1 1.0))])
    (check-equal? (map fields-of (batch-fits rows y ends #:weights (make-list 60 one)))
                  (map fields-of (batch-fits rows y ends)))))

(define (fields-with-counts m counts)
  (match (fields-of m)
    [(fields classes _ theta theta-low raw-var epsilon var-smoothing priors)
     (fields classes counts theta theta-low raw-var epsilon var-smoothing priors)]))

(test-case "every weight times a power of two changes only the counts"
  (define rows (noise-rows 60 3))
  (define y (cycle 60 'a 'b 'c))
  (define weights (random-weights 60 1))
  (define (weighed by)
    (batch-fits rows y '(10 11 60) #:weights (map (lambda (weight) (* by weight)) weights)))
  (define plain (weighed 1.0))
  (for ([power (in-list '(-900 -1 900))])
    (define by (expt 2.0 power))
    (for ([got (in-list (weighed by))]
          [want (in-list plain)])
      (check-equal?
       (fields-of got)
       (fields-with-counts want (map (lambda (n) (* by n)) (fields-counts (fields-of want))))))))

(test-case "rows of weight 0 change nothing, and add no class"
  (define rows (noise-rows 40 2))
  (define y (cycle 40 'a 'b))
  (define weights (random-weights 40 1))
  (define want (map fields-of (batch-fits rows y '(10 40) #:weights weights)))
  (for ([row (in-list '((-1.7e308 9.0) (0.0 0.0) (1e200 1.7e308)))]
        [class (in-list '(a b never))])
    (define (with-row xs x)
      (append (list x) (take xs 5) (list x) (take (list-tail xs 5) 5) (list-tail xs 10) (list x)))
    (check-equal?
     (map
      fields-of
      (batch-fits (with-row rows row) (with-row y class) '(12 43) #:weights (with-row weights 0.0)))
     want)))

(test-case "a class with only rows of weight 0 in a batch stays as it was"
  (define rows '((0 1) (2 5) (4 4) (9 3) (1e9 1e9)))
  (check-equal? (fields-of (fit-batches rows '(a a b b a) '(3 5) #:weights '(1.0 1.0 1.0 1.0 0.0)))
                (fields-of (fit-batches (take rows 4) '(a a b b) '(3 4)))))

(test-case "a batch whose weights are all 0 gives back the result it was given"
  (define fitted (fit-rows '((0 1) (2 5)) '(a b)))
  (check-eq? (gaussian-nb-partial-fit fitted
                                      (list*->host-matrix '((1 2) (3 4)))
                                      '(a new)
                                      #:sample-weight (floats 0.0 0.0))
             fitted))

(define (check-exact-statistics fitted xs weights)
  (define-values (mean variance) (exact-statistics xs weights))
  (match-define (fields _ _ (list (list got-mean)) _ (list (list got-variance)) _ _ _)
    (fields-of fitted))
  (check-relative (list got-mean got-variance) (map real->double-flonum (list mean variance)) 1e-13))

(define light-and-far '((1e10 . 1e-300) (1e150 . 1e-320) (-1e10 . 1e-40)))

(test-case "the statistics of a weighted batch are the exact ones"
  (for* ([offset (in-list offsets)]
         [seed (in-range 5)])
    (define xs (append* (noise-rows 50 1 #:seed (add1 seed) #:offset offset)))
    (define weights (random-weights 50 seed))
    (check-exact-statistics (fit-batches (map list xs) (cycle 50 'a) '(50) #:weights weights)
                            xs
                            weights)
    (for ([extra (in-list light-and-far)])
      (match-define (cons x weight) extra)
      (define all (cons x xs))
      (define all-weights (cons weight weights))
      (check-exact-statistics (fit-batches (map list all) (cycle 51 'a) '(51) #:weights all-weights)
                              all
                              all-weights))))

(define (check-exact-batch xs)
  (check-exact-statistics
   (gaussian-nb-partial-fit #f (apply column xs) (map (lambda (_) 'a) xs) #:var-smoothing 0)
   xs
   (map (lambda (_) 1) xs)))

(test-case "a first row far from 10,000 others costs their mean no digits"
  (check-exact-batch (cons 1e6 (append* (noise-rows 10000 1)))))

(test-case "values a few last places apart have their exact variance about a mean that is rounded"
  (for* ([base (in-list '(0.1 1.0 1.7e9))]
         [steps (in-list '((0 0 1) (0 1 1 3) (0 1 2 4 8 9 9)))])
    (check-exact-batch (map (lambda (step) (* base (+ 1.0 (* step (expt 2.0 -51))))) steps))))

(test-case "a light batch far away leaves the digits of the others, whichever comes first"
  (define xs '(0.1 0.2 0.7 0.9))
  (define start (gaussian-nb-partial-fit #f (apply column xs) '(a a a a)))
  (check-exact-statistics start xs '(1 1 1 1))
  (for ([extra (in-list light-and-far)])
    (match-define (cons x weight) extra)
    (define (light-batch result)
      (gaussian-nb-partial-fit result
                               (column x (* 2 x))
                               '(a a)
                               #:sample-weight (floats weight weight)))
    (for ([fitted (in-list
                   (list (light-batch start)
                         (gaussian-nb-partial-fit (light-batch #f) (apply column xs) '(a a a a))))])
      (check-exact-statistics fitted (list* x (* 2 x) xs) (list* weight weight '(1 1 1 1))))))

(test-case "result, X, y, priors and weights stay as they were"
  (define rows (noise-rows 30 2))
  (define X (list*->host-matrix rows))
  (define y (list->host-vector (cycle 30 0 1)))
  (define weights (list->host-vector (random-weights 30 1)))
  (define priors (floats 0.25 0.75))
  (define result (gaussian-nb-fit X y))
  (define (all-data)
    (list (fields-of result) (map ->data (list X y weights priors))))
  (define before (all-data))
  (gaussian-nb-partial-fit result X y #:sample-weight weights #:priors priors #:var-smoothing 1)
  (check-equal? (all-data) before))

(define (parameters m)
  (define all (fields-of m))
  (list (fields-priors all) (fields-var-smoothing all)))

(test-case "the parameters of the first batch hold until they are given again"
  (define X (column 0 1 3 4))
  (define y '(a a b b))
  (define plain (gaussian-nb-partial-fit #f X y))
  (define defaults (gaussian-nb-params))
  (check-equal? (parameters plain)
                (list (hash-ref defaults 'priors) (hash-ref defaults 'var-smoothing)))
  (define given (gaussian-nb-partial-fit #f X y #:priors (floats 0.25 0.75) #:var-smoothing 1/2))
  (define kept (gaussian-nb-partial-fit given (column 5) '(b)))
  (check-equal? (parameters kept) '((0.25 0.75) 0.5))
  (check-equal? (->data (gaussian-nb-result-class-prior kept)) '(0.25 0.75))
  (check-relative (list (gaussian-nb-result-epsilon kept))
                  (list (* 0.5 (real->double-flonum (exact-variance '(0 1 3 4 5)))))
                  1e-15)
  (define replaced
    (gaussian-nb-partial-fit kept (column 5) '(b) #:priors (floats 0.5 0.5) #:var-smoothing 0))
  (check-equal? (parameters replaced) '((0.5 0.5) 0.0))
  (define shared (gaussian-nb-partial-fit replaced (column 5) '(b) #:priors #f))
  (check-equal? (parameters shared) '(#f 0.0))
  (check-equal? (->data (gaussian-nb-result-class-prior shared)) (list (/ 2.0 7.0) (/ 5.0 7.0)))
  (define only-parameters
    (gaussian-nb-partial-fit given
                             (column 9)
                             '(b)
                             #:sample-weight (floats 0.0)
                             #:priors #f
                             #:var-smoothing 0.25))
  (check-equal? (parameters only-parameters) '(#f 0.25))
  (check-equal? (gaussian-nb-result-epsilon only-parameters) (* 0.25 2.5)))

(test-case "a batch that adds a class can bring the priors"
  (define given (gaussian-nb-partial-fit #f (column 0 1 3 4) '(a a c c) #:priors (floats 0.25 0.75)))
  (define wider (gaussian-nb-partial-fit given (column 9) '(b) #:priors (floats 0.2 0.3 0.5)))
  (check-equal? (gaussian-nb-result-classes wider) '(a b c))
  (check-equal? (->data (gaussian-nb-result-class-prior wider)) '(0.2 0.3 0.5)))

(test-case "every kind of class gives the same statistics"
  (define rows (noise-rows 60 3))
  (define ends '(10 11 60))
  (match-define (fields _ counts theta theta-low raw-var epsilon _ _)
    (fields-of (fit-batches rows (cycle 60 'a 'b 'c) ends)))
  (for ([classes (in-list '((-3 0 12) ("a" "b" "c")))])
    (check-equal? (fields-of (fit-batches rows (apply cycle 60 classes) ends))
                  (fields classes counts theta theta-low raw-var epsilon 1e-9 #f))))

(define beyond (expt 2 63))

(test-case "predictions are a host-vector if every batch gave one, and else a list"
  (define X (column 0 1 3 4))
  (define asked (column 0 4 100))
  (define codes (list->host-vector '(0 0 7 7)))
  (define by-vector (gaussian-nb-partial-fit (gaussian-nb-fit X codes) X codes))
  (define predicted (gaussian-nb-predict by-vector asked))
  (check-equal? (host-vector-dtype predicted) 'int64)
  (check-equal? (->data predicted) '(0 7 7))
  (define mixed (gaussian-nb-partial-fit by-vector (column 99 101) (list beyond beyond)))
  (check-equal? (gaussian-nb-predict mixed asked) (list 0 7 beyond))
  (check-equal? (gaussian-nb-predict (gaussian-nb-partial-fit mixed X codes) asked) (list 0 7 beyond))
  (check-equal? (gaussian-nb-predict (gaussian-nb-partial-fit (gaussian-nb-fit X '(0 0 7 7)) X codes)
                                     asked)
                '(0 7 7)))

(test-case "a stream of 2,000 batches holds no more memory than one of 100"
  (define X (noise 100 4))
  (define y (cycle 100 'a 'b 'c))
  (define (continued result batches)
    (for/fold ([result result]) ([_ (in-range batches)])
      (gaussian-nb-partial-fit result X y)))
  (define early (continued #f 100))
  (define before (settled-memory-use))
  (define late (continued early 1900))
  (check < (- (settled-memory-use) before) (* 1024 1024))
  (check-equal? (apply + (fields-counts (fields-of late))) 200000.0))

(define (observed m)
  (list (fields-of m)
        (->data (gaussian-nb-predict m (noise 20 3 #:seed 5)))
        (->data (gaussian-nb-predict-proba m (noise 20 3 #:seed 5)))))

(test-case "an answer saved and loaded is the same to the bit, and goes on to the same bits"
  (define X (noise 60 3 #:seed 4))
  (define weights (list->host-vector (random-weights 60 1)))
  (for* ([y (in-list (list (cycle 60 'a 'b 'c)
                           (cycle 60 "a" "b" "c")
                           (cycle 60 0 1 2)
                           (list->host-vector (cycle 60 0 1 2))))]
         [priors (in-list (list #f (floats 0.2 0.7 0.1)))])
    (define (continued result)
      (gaussian-nb-partial-fit result X y #:sample-weight weights #:priors priors))
    (define fitted (continued (continued #f)))
    (check-reloaded observed fitted)
    (check-equal? (model->bytes (reloaded fitted)) (model->bytes fitted))
    (check-equal? (observed (continued (reloaded fitted))) (observed (continued fitted)))))

(test-case "the manual's examples give what it shows"
  (define monday (gaussian-nb-partial-fit #f (column 1 2 3 9) '(calm calm calm windy)))
  (define tuesday (gaussian-nb-partial-fit monday (column 7) '(windy)))
  (check-equal? (->data (gaussian-nb-result-theta tuesday)) '((2.0) (8.0)))
  (check-equal? (gaussian-nb-predict tuesday (column 4 5)) '(calm windy))
  (check-equal?
   (gaussian-nb-result-classes (gaussian-nb-partial-fit tuesday (column 30 34) '(storm storm)))
   '(calm storm windy))
  (check-equal? (->data (gaussian-nb-result-class-count
                         (gaussian-nb-partial-fit #f
                                                  (column 1 3 9)
                                                  '(calm calm windy)
                                                  #:sample-weight (list->host-vector '(2 1 0.5)))))
                '(3.0 0.5)))
