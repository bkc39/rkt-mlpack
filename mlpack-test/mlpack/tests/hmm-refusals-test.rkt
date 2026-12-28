#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/array blank-matrix)
         mlpack/mixture
         (only-in racket/list append*)
         (only-in racket/match match match-define)
         rackunit
         (only-in "private/gaussian-fields.rkt" both-types column unit-spreads)
         (only-in "private/hmms.rkt"
                  categorical-by-hand
                  categorical-fields-with
                  categorical-problems
                  dice
                  fit-like
                  gaussian-by-hand
                  gaussian-fields-with
                  gaussian-problems
                  mixture-by-hand
                  mixture-fields-with
                  mixture-problems
                  symbols)
         (only-in "private/laws.rkt"
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  floats
                  noise)
         (only-in "private/model-probes.rkt" ->data))

;; Each fault is a message and the arguments that cause it, in the order of the checks.
(define (call fit arguments)
  (define keywords (sort (remq '#:X (hash-keys arguments)) keyword<?))
  (keyword-apply fit
                 keywords
                 (map (lambda (key) (hash-ref arguments key)) keywords)
                 (list (hash-ref arguments '#:X))))

(define asked-of-a-start '(#:n-components #:n-mix #:n-features #:covariance-type))

;; Whether the second fault can be made beside the first without changing its message.
(define (joins? arguments other)
  (define (gives? keys)
    (for/or ([key (in-list keys)])
      (hash-has-key? arguments key)))
  (not (or (gives? (hash-keys other))
           (and (hash-has-key? other '#:warm-start) (gives? asked-of-a-start)))))

(define (merged one other)
  (for/fold ([both one]) ([(key value) (in-hash other)])
    (hash-set both key value)))

(define (check-faults name fit base faults)
  (define paired
    (let loop ([faults faults])
      (match faults
        [(list _) '()]
        [(cons (cons message arguments) later)
         (define next
           (for/first ([fault (in-list later)]
                       #:do [(match-define (cons _ other) fault)]
                       #:when (joins? arguments other))
             other))
         (define rest (loop later))
         (if next
             (cons (cons message (merged arguments next)) rest)
             rest)])))
  (check-all-refusals (for/list ([fault (in-list (append faults paired))])
                        (match-define (cons message arguments) fault)
                        (cons (string-append name ": " message)
                              (lambda () (call fit (merged base arguments)))))))

(define (rows . lists)
  (list*->host-matrix lists))

;; The faults of n-mix come after those of n-components.
(define (rows-faults start name #:n-mix [of-n-mix '()])
  `(("X: expected a host-matrix, got 7" . ,(hash '#:X 7))
    ("X: expected at least 1 row, got 0" . ,(hash '#:X (blank-matrix 0 2)))
    ("X: expected at least 1 column, got 0" . ,(hash '#:X (blank-matrix 4 0)))
    ("lengths: expected a list of positive integers or #f, got 4" . ,(hash '#:lengths 4))
    ("lengths: expected a list of positive integers or #f, got '(4 0)" . ,(hash '#:lengths '(4 0)))
    ("lengths: expected a sum of 4, the rows of X, got 5" . ,(hash '#:lengths '(2 3)))
    ("lengths: expected a sum of 4, the rows of X, got 0" . ,(hash '#:lengths '()))
    (,(format "warm-start: expected a ~a or #f, got 7" name) . ,(hash '#:warm-start 7))
    ("X: expected 2 columns, got 1" . ,(hash '#:warm-start start '#:X (column 1 2 3 4)))
    ("n-components: expected 2, the states of warm-start, got 3" . ,(hash '#:warm-start start
                                                                          '#:n-components 3))
    ("n-components: expected an exact integer from 1 to 4, got 5" . ,(hash '#:n-components 5))
    ("n-components: expected an exact integer from 1 to 4, got 0" . ,(hash '#:n-components 0))
    ,@of-n-mix
    ("covariance-type: expected one of diag, full, got 'tied" . ,(hash '#:covariance-type 'tied))
    ("covariance-type: expected one of diag, full, got 'tied" . ,(hash '#:warm-start start
                                                                       '#:covariance-type 'tied))
    ("covariance-type: expected diag, the type of warm-start, got full"
     . ,(hash '#:warm-start start '#:covariance-type 'full))
    ("tol: expected a finite real of at least 0, got -1" . ,(hash '#:tol -1))
    ("tol: expected a finite real of at least 0, got +inf.0" . ,(hash '#:tol +inf.0))
    ("reg-covar: expected a finite real of at least 0, got -1" . ,(hash '#:reg-covar -1))
    ("n-iter: expected an exact integer of at least 0, got -1" . ,(hash '#:n-iter -1))
    ("random-state: expected an exact integer of at least 0, got 0.5" . ,(hash '#:random-state 0.5))
    ("states: expected #f with a warm-start" . ,(hash '#:states (symbols 0 0 1 1)
                                                      '#:warm-start start))
    ,@(states-faults)
    ("X: expected finite values, got +nan.0 at row 1, column 0"
     . ,(hash '#:X (rows '(0 1) '(+nan.0 1) '(+inf.0 1) '(0 0))))
    ("X: the values are too large for their squared distances"
     . ,(hash '#:X (rows '(0 1) '(1e160 1) '(0 1) '(0 0))))))

(define (states-faults)
  `(("states: expected an int64 host-vector or #f, got '(0 0 1 1)" . ,(hash '#:states '(0 0 1 1)))
    ("states: expected an int64 host-vector or #f, got #<host-vector float64[4] [0.0 0.0 0.0 0.0]>"
     . ,(hash '#:states (floats 0.0 0.0 0.0 0.0)))
    ("states: expected 4 elements, got 3" . ,(hash '#:states (symbols 0 0 0)))
    ("states: expected values from 0 to 0, got 1 at element 2" . ,(hash '#:states (symbols 0 0 1 -1)))
    ("states: expected values from 0 to 2, got -1 at element 1" . ,(hash '#:states (symbols 2 -1 7 0)
                                                                         '#:n-components 3))
    ("states: no row is in state 1" . ,(hash '#:states (symbols 0 0 3 3) '#:n-components 4))))

(define (n-mix-faults start)
  `(("n-mix: expected 2, the components of each state of warm-start, got 1"
     . ,(hash '#:warm-start start '#:n-mix 1))
    ("n-mix: expected an exact integer from 1 to 4, got 5" . ,(hash '#:n-mix 5))
    ("n-mix: expected an exact integer from 1 to 4, got 0" . ,(hash '#:n-mix 0))))

(define (categorical-faults start)
  `(("X: expected an int64 host-vector, got 7" . ,(hash '#:X 7))
    ("X: expected an int64 host-vector, got #<host-vector float64[1] [0.0]>"
     . ,(hash '#:X (floats 0.0)))
    ("X: expected at least 1 element, got 0" . ,(hash '#:X (symbols)))
    ("lengths: expected a list of positive integers or #f, got '(3 1.0)" .
                                                                         ,(hash '#:lengths '(3 1.0)))
    ("lengths: expected a sum of 4, the elements of X, got 5" . ,(hash '#:lengths '(2 3)))
    ("warm-start: expected a categorical-hmm-result or #f, got 7" . ,(hash '#:warm-start 7))
    ("n-components: expected 2, the states of warm-start, got 3" . ,(hash '#:warm-start start
                                                                          '#:n-components 3))
    ("n-components: expected an exact integer of at least 1, got 0" . ,(hash '#:n-components 0))
    ("n-features: expected 2, the symbols of warm-start, got 3" . ,(hash '#:warm-start start
                                                                         '#:n-features 3))
    ("n-features: expected an exact integer of at least 1, got 0" . ,(hash '#:n-features 0))
    ("X: expected symbols from 0 to 0, got 1 at element 1" . ,(hash '#:n-features 1
                                                                    '#:X (symbols 0 1 1 0)))
    ("X: expected symbols from 0 to 1, got -1 at element 1" . ,(hash '#:X (symbols 0 -1 1 -2)))
    ("X: expected symbols from 0 to 1, got 2 at element 3" . ,(hash '#:warm-start start
                                                                    '#:X (symbols 0 1 1 2)))
    ("tol: expected a finite real of at least 0, got -1" . ,(hash '#:tol -1))
    ("n-iter: expected an exact integer of at least 0, got 1.5" . ,(hash '#:n-iter 1.5))
    ("random-state: expected an exact integer of at least 0, got -1" . ,(hash '#:random-state -1))
    ("states: expected #f with a warm-start" . ,(hash '#:states (symbols 0 0 1 1)
                                                      '#:warm-start start))
    ,@(states-faults)))

(define (two-in-each means variances)
  (mixture-by-hand 'diag
                   '(0.5 0.5)
                   '((0.9 0.1) (0.2 0.8))
                   '((0.5 0.5) (0.5 0.5))
                   (list means means)
                   (list variances variances)))

(test-case "a fit refuses each wrong argument, and the first of two"
  (check-faults
   "gaussian-hmm-fit"
   gaussian-hmm-fit
   (hash '#:X (rows '(0 1) '(1 0) '(5 5) '(6 5)))
   (rows-faults
    (gaussian-by-hand 'diag '(0.5 0.5) '((0.5 0.5) (0.5 0.5)) '((0 0) (5 5)) '((1 1) (1 1)))
    "gaussian-hmm-result"))
  (define mixture (two-in-each '((0 0) (5 5)) '((1 1) (1 1))))
  (check-faults "gmm-hmm-fit"
                gmm-hmm-fit
                (hash '#:X (rows '(0 1) '(1 0) '(5 5) '(6 5)))
                (rows-faults mixture "gmm-hmm-result" #:n-mix (n-mix-faults mixture)))
  (check-faults "categorical-hmm-fit"
                categorical-hmm-fit
                (hash '#:X (symbols 0 1 1 0))
                (categorical-faults (dice))))

(test-case "parameters made without a start do not fit beside one of more states"
  (define X (symbols 0 1 1 0))
  (check-refusals ["categorical-hmm-fit: n-components: expected 2, the states of warm-start, got 1"
                   (categorical-hmm-fit X #:params (categorical-hmm-params) #:warm-start (dice))])
  (check-true (hmm-result? (categorical-hmm-fit X
                                                #:params (categorical-hmm-params #:n-components 2)
                                                #:warm-start (dice)))))

(test-case "a state without variance is refused, and a larger reg-covar accepts it"
  (define message "gaussian-hmm-fit: X: a state has too little variance, even with reg-covar")
  (for ([covariance-type (in-list both-types)]
        [spreads (in-list unit-spreads)])
    (define (fit reg-covar #:states [states #f] #:warm-start [start #f] #:X [X (column 0 0 0 5)])
      (gaussian-hmm-fit X
                        #:n-components 2
                        #:covariance-type covariance-type
                        #:states states
                        #:warm-start start
                        #:reg-covar reg-covar))
    (define start
      (gaussian-by-hand covariance-type '(0.5 0.5) '((0.5 0.5) (0.5 0.5)) '((0) (1000)) spreads))
    (check-refusals [message (fit 0)]
                    [message (fit 0 #:states (symbols 0 0 0 1))]
                    [message (fit 0 #:warm-start start #:X (column 0 1 2 1000))])
    (check-true (hmm-result? (fit 1e-6)))
    (check-true (hmm-result? (fit 1e-6 #:states (symbols 0 0 0 1))))
    (check-true (hmm-result? (fit 1e-6 #:warm-start start #:X (column 0 1 2 1000))))
    (check-refusals
     ["gaussian-hmm-fit: reg-covar: the value is too large for the variances of X"
      (gaussian-hmm-fit (column 0 1e153) #:covariance-type covariance-type #:reg-covar 1.797e308)])))

(test-case "a known state of too few rows for its components is refused"
  (define X (column 0 1 2 3 4 5))
  (define (fit n-mix . states)
    (gmm-hmm-fit X #:states (apply symbols states) #:n-components 2 #:n-mix n-mix))
  (check-refusals
   ["gmm-hmm-fit: states: expected at least 2 rows in state 1, got 1" (fit 1 0 0 0 0 0 1)]
   ["gmm-hmm-fit: states: expected at least 2 rows in state 0, got 1" (fit 2 0 1 1 1 1 1)]
   ["gmm-hmm-fit: states: expected at least 3 rows in state 1, got 2" (fit 3 0 0 0 0 1 1)]
   ["gmm-hmm-fit: states: no row is in state 1" (fit 6 0 0 0 0 0 0)])
  (check-true (gmm-hmm-result? (fit 3 0 0 0 1 1 1))))

(test-case "a component without variance is refused, and a larger reg-covar accepts it"
  (define message "gmm-hmm-fit: X: a component has too little variance, even with reg-covar")
  (define X (column 0 0 0 5))
  (define nearer (column 0 1 2 1000))
  (define start (two-in-each '((0) (1000)) '((1) (1))))
  (for ([covariance-type (in-list both-types)])
    (define (fit reg-covar #:states [states #f] #:n-mix [n-mix 2])
      (gmm-hmm-fit X
                   #:n-components 2
                   #:n-mix n-mix
                   #:covariance-type covariance-type
                   #:states states
                   #:reg-covar reg-covar))
    (define states (symbols 0 0 1 1))
    (check-refusals [message (fit 0)] [message (fit 0 #:n-mix 1)] [message (fit 0 #:states states)])
    (check-true (hmm-result? (fit 1e-6)))
    (check-true (hmm-result? (fit 1e-6 #:n-mix 4)))
    (check-true (hmm-result? (fit 1e-6 #:states states)))
    (check-refusals
     ["gmm-hmm-fit: reg-covar: the value is too large for the variances of X"
      (gmm-hmm-fit (column 0 1e153) #:covariance-type covariance-type #:reg-covar 1.797e308)]))
  (check-refusals [message (gmm-hmm-fit nearer #:warm-start start #:reg-covar 0)])
  (check-true (hmm-result? (gmm-hmm-fit nearer #:warm-start start #:reg-covar 1e-6))))

(define asks
  (list (cons "hmm-predict" hmm-predict)
        (cons "hmm-predict-proba" hmm-predict-proba)
        (cons "hmm-decode" hmm-decode)
        (cons "hmm-score" hmm-score)))

(define (gaussian)
  (gaussian-by-hand 'diag '(0.5 0.5) '((0.9 0.1) (0.2 0.8)) '((0 0) (5 5)) '((1 1) (1 1))))

(test-case "a question refuses a wrong result, X or lengths"
  (define X (noise 3 2))
  (define three (symbols 0 1 1))
  (check-all-refusals
   (for*/list ([ask (in-list asks)]
               [row (in-list
                     `(("result: expected a hidden Markov model, got 7" 7 ,X #f)
                       ("X: expected a host-matrix, got 7" ,(gaussian) 7 #f)
                       ("X: expected at least 1 row, got 0" ,(gaussian) ,(blank-matrix 0 2) #f)
                       ("X: expected 2 columns, got 1" ,(gaussian) ,(column 1 2 3) (4))
                       ("lengths: expected a sum of 3, the rows of X, got 4" ,(gaussian) ,X (4))
                       ("X: expected finite values, got +nan.0 at row 1, column 0" ,(gaussian)
                                                                                   ,(rows '(0 0)
                                                                                          '(+nan.0 0))
                                                                                   #f)
                       ("X: expected an int64 host-vector, got 7" ,(dice) 7 #f)
                       ("X: expected at least 1 element, got 0" ,(dice) ,(symbols) #f)
                       ("X: expected symbols from 0 to 1, got 2 at element 1" ,(dice)
                                                                              ,(symbols 0 2 5)
                                                                              (4))
                       ("lengths: expected a sum of 3, the elements of X, got 4" ,(dice) ,three (4))
                       ("lengths: expected a list of positive integers or #f, got '(0)" ,(dice)
                                                                                        ,three
                                                                                        (0))))])
     (match-define (cons name answer) ask)
     (match-define (list message result asked lengths) row)
     (cons (string-append name ": " message) (lambda () (answer result asked #:lengths lengths)))))
  (check-refusals ["hmm-sample: result: expected a hidden Markov model, got 7" (hmm-sample 7)]
                  ["hmm-sample: n-samples: expected an exact integer of at least 1, got 0"
                   (hmm-sample (dice) 0)]
                  ["hmm-sample: random-state: expected an exact integer of at least 0, got -1"
                   (hmm-sample (dice) #:random-state -1)]))

(test-case "an impossible sequence is refused at its first impossible row, and scores -inf.0"
  (define never-2
    (categorical-by-hand '(0.5 0.5) '((0.5 0.5) (0.5 0.5)) '((0.5 0.5 0) (0.25 0.75 0))))
  (define held (categorical-by-hand '(1 0) '((1 0) (0 1)) '((1 0) (0 1))))
  (define far
    (gaussian-by-hand 'diag '(0.5 0.5) '((0.5 0.5) (0.5 0.5)) '((0) (1)) '((1e-300) (1e-300))))
  (define far-mixture (two-in-each '((0) (1)) '((1e-300) (1e-300))))
  (define good '(0 1 0 1 1))
  (for ([row (in-list `((,never-2 ,(symbols 0 2 1) #f 1)
                        (,never-2 ,(apply symbols (append* (list good '(0 2 1)))) (5 3) 6)
                        (,held ,(symbols 0 0 1 0) #f 2)
                        (,held ,(symbols 0 0 1 0) (2 2) 2)
                        (,far ,(column 0 1 1e10) #f 2)
                        (,far-mixture ,(column 0 1 1e10) #f 2)))])
    (match-define (list m X lengths impossible) row)
    (define name (symbol->string (object-name (fit-like m))))
    (define (message under)
      (format "X: row ~a is impossible under ~a" impossible under))
    (check-equal? (hmm-score m X #:lengths lengths) -inf.0)
    (check-all-refusals
     (append (for/list ([ask (in-list asks)]
                        #:do [(match-define (cons name answer) ask)]
                        #:unless (eq? answer hmm-score))
               (cons (string-append name ": " (message "the model"))
                     (lambda () (answer m X #:lengths lengths))))
             (for/list ([n-iter (in-list '(0 5))])
               (cons (string-append name ": " (message "warm-start"))
                     (lambda ()
                       ((fit-like m) X #:warm-start m #:lengths lengths #:n-iter n-iter))))))))

;; The wrong tol is a later fault: without its check on a table, a fit refuses that instead of
;; asking the system for the table.
(test-case "a symbol, count or length far too large is refused at no cost that grows with it"
  (define enormous (expt 10 200000))
  (define many (blank-matrix 100000 1))
  (define one-column (blank-matrix 1024 1))
  (define few-and-wide (blank-matrix 129 1024))
  (define tall (blank-matrix 1024 257))
  (define wide (blank-matrix 900 1500))
  (define two-rows (blank-matrix 2 11586))
  (check-cheap-refusals
   [(string-append "categorical-hmm-fit: X: a table of 2 by 1000000000001 probabilities, for the "
                   "symbol at element 1, is too large, expected at most 134217728")
    (categorical-hmm-fit (symbols 0 1000000000000 1) #:n-components 2 #:tol -1)]
   [(string-append "categorical-hmm-fit: X: a table of 1 by 9223372036854775808 probabilities, for "
                   "the symbol at element 2, is too large, expected at most 134217728")
    (categorical-hmm-fit (symbols 0 7 (sub1 (expt 2 63))) #:tol -1)]
   [(string-append "categorical-hmm-fit: n-features: a table of 1 by 9223372036854775807 "
                   "probabilities is too large, expected at most 134217728")
    (categorical-hmm-fit (symbols 0) #:n-features (sub1 (expt 2 63)) #:tol -1)]
   [(string-append "categorical-hmm-fit: n-components: a table of 100000 by 100000 probabilities "
                   "is too large, expected at most 134217728")
    (categorical-hmm-fit (symbols 0) #:n-components 100000 #:tol -1)]
   [(string-append "categorical-hmm-fit: n-components: a table of 1000000000 by 1000000000 "
                   "probabilities is too large, expected at most 134217728")
    (categorical-hmm-fit (symbols 0 1) #:n-components 1000000000 #:tol -1)]
   [(string-append "gmm-hmm-fit: n-components: a table of 100000 by 100000 probabilities is too "
                   "large, expected at most 134217728")
    (gmm-hmm-fit many #:n-components 100000 #:tol -1)]
   ["gmm-hmm-fit: n-mix: 10000 by 100000 components are too many, expected at most 524288"
    (gmm-hmm-fit many #:n-components 10000 #:n-mix 100000 #:tol -1)]
   ["gmm-hmm-fit: n-mix: 1024 by 1024 components are too many, expected at most 524288"
    (gmm-hmm-fit one-column #:n-components 1024 #:n-mix 1024 #:tol -1)]
   [(string-append "gmm-hmm-fit: n-mix: a table of 129 by 1048576 covariances is too large, "
                   "expected at most 134217728")
    (gmm-hmm-fit few-and-wide #:n-components 3 #:n-mix 43 #:covariance-type 'full #:tol -1)]
   [(string-append "gmm-hmm-fit: n-mix: a table of 524288 by 257 covariances is too large, "
                   "expected at most 134217728")
    (gmm-hmm-fit tall #:n-components 512 #:n-mix 1024 #:tol -1)]
   [(string-append "gmm-hmm-fit: n-components: a table of 900 by 2250000 covariances is too large, "
                   "expected at most 134217728")
    (gmm-hmm-fit wide #:n-components 900 #:covariance-type 'full #:tol -1)]
   [(string-append "gmm-hmm-fit: covariance-type: a table of 1 by 134235396 covariances is too "
                   "large, expected at most 134217728")
    (gmm-hmm-fit two-rows #:covariance-type 'full #:tol -1)]
   [(string-append "gaussian-hmm-fit: lengths: expected a sum of 2, the rows of X, got "
                   "#<exact number of more than 1024 bits>")
    (gaussian-hmm-fit (column 0 1) #:lengths (list enormous))]))

(define later-fault "gmm-hmm-fit: tol: expected a finite real of at least 0, got -1")

(test-case "the states may have 524,288 components in all, and no more"
  (define X (blank-matrix 1024 1))
  (check-refusals [later-fault (gmm-hmm-fit X #:n-components 512 #:n-mix 1024 #:tol -1)]
                  ["gmm-hmm-fit: n-mix: 513 by 1024 components are too many, expected at most 524288"
                   (gmm-hmm-fit X #:n-components 513 #:n-mix 1024 #:tol -1)]))

(test-case "a table of covariances may have 134,217,728 cells, and no more"
  (check-refusals
   [later-fault (gmm-hmm-fit (blank-matrix 128 1024) #:n-mix 128 #:covariance-type 'full #:tol -1)]
   [later-fault (gmm-hmm-fit (blank-matrix 1024 256) #:n-components 512 #:n-mix 1024 #:tol -1)]))

(define (check-problems name result fields-with problems #:expected [expected "float64 arrays"])
  (check-all-refusals
   (append (for/list ([overrides (in-list '(((converged 1)) ((n-iter 1.0)) ((log-likelihood 1))))])
             (cons (format "~a: expected ~a, a boolean, a count and a flonum" name expected)
                   (lambda () (apply result (fields-with overrides)))))
           (for/list ([problem (in-list problems)])
             (match-define (cons message overrides) problem)
             (cons (string-append name ": " message)
                   (lambda () (apply result (fields-with overrides))))))))

(test-case "a result refuses fields that are not a model's"
  (check-problems "gaussian-hmm-result" gaussian-hmm-result gaussian-fields-with gaussian-problems)
  (check-problems "gmm-hmm-result"
                  gmm-hmm-result
                  mixture-fields-with
                  mixture-problems
                  #:expected "float64 arrays and lists of them")
  (check-problems "categorical-hmm-result"
                  categorical-hmm-result
                  categorical-fields-with
                  categorical-problems)
  (match-define (cons startprob rest) (gaussian-fields-with '()))
  (check-refusals ["gaussian-hmm-result: expected float64 arrays, a boolean, a count and a flonum"
                   (apply gaussian-hmm-result (->data startprob) rest)]
                  ["gaussian-hmm-result: expected float64 arrays, a boolean, a count and a flonum"
                   (apply gaussian-hmm-result (symbols 1 0) rest)])
  (match-define (list* chances
                       transmat
                       weights
                       (and of-means (cons one-means _))
                       (and of-covariances (cons (cons covariance _) _))
                       stopping)
    (mixture-fields-with '()))
  (define types
    (string-append "gmm-hmm-result: expected float64 arrays and lists of them, a boolean, a count "
                   "and a flonum"))
  (define (made means covariances)
    (apply gmm-hmm-result chances transmat weights means covariances stopping))
  (check-refusals [types (made one-means of-covariances)]
                  [types (made (map ->data of-means) of-covariances)]
                  [types (made of-means covariance)]
                  [types (made of-means (map ->data of-covariances))]))
