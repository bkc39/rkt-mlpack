#lang racket/base

(require (only-in datasets/core dataset-table-column load-dataset-table)
         mlpack/core
         mlpack/mixture
         (only-in racket/list argmax index-of remove-duplicates)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/math pi sqr)
         rackunit
         (only-in "private/gaussian-fields.rkt" both-types column unit-spreads)
         (only-in "private/hmms.rkt"
                  answers
                  categorical-by-hand
                  dice
                  fit-like
                  for-each-start
                  gaussian-by-hand
                  load-iris
                  log-likelihood-of
                  mixture-by-hand
                  n-iter-of
                  parameters
                  permuted
                  steps
                  symbols
                  throws)
         (only-in "private/laws.rkt" mean noise)
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/moments.rkt" check-standard-error covariance-of diagonal-of with-reg-covar)
         (only-in "private/twin.rkt" check-near-largest check-relative))

(define (sum xs)
  (apply + xs))

;; densities holds, for each row, its density in each state.
(define (weighed-paths startprob transmat densities)
  (define leaving (list->vector transmat))
  (define (extended weighed row)
    (for*/list ([(path weight) (in-hash weighed)]
                #:do [(match-define (cons before _) path)]
                [(step state) (in-indexed (map * (vector-ref leaving before) row))])
      (cons (cons state path) (* weight step))))
  (match-define (cons first-row later) densities)
  (for/fold ([weighed (for/hash ([(step state) (in-indexed (map * startprob first-row))])
                        (values (list state) step))]
             #:result (for/hash ([(path weight) (in-hash weighed)])
                        (values (reverse path) weight)))
            ([row (in-list later)])
    (make-immutable-hash (extended weighed row))))

(define (normal-density x mean)
  (/ (exp (/ (sqr (- x mean)) -2.0)) (sqrt (* 2 pi))))

(define (check-every-path m X densities)
  (match-define (list* startprob transmat _) (parameters m))
  (match-define (list path probabilities best decoded score) (answers m X))
  (define weighed (weighed-paths startprob transmat densities))
  (define total (sum (hash-values weighed)))
  (match-define (cons likeliest most) (argmax cdr (hash->list weighed)))
  (check-within score (log total) 1e-10)
  (check-within best (log most) 1e-10)
  (check-equal? path likeliest)
  (check-equal? decoded likeliest)
  (for ([row (in-list probabilities)]
        [t (in-naturals)])
    (define by-state
      (for/list ([state (in-range (length startprob))])
        (/ (sum (for/list ([(path weight) (in-hash weighed)]
                           #:when (= (list-ref path t) state))
                  weight))
           total)))
    (check-within row by-state 1e-10)))

(test-case "scores, probabilities and paths are those of a sum over every path"
  (match-define (list _ _ emissionprob) (parameters (dice)))
  (check-every-path (dice)
                    throws
                    (for/list ([throw (in-list (->data throws))])
                      (map (lambda (row) (list-ref row throw)) emissionprob)))
  (define rows '(0 0.5 5 2.5 6))
  (for ([covariance-type (in-list both-types)]
        [covariances (in-list unit-spreads)])
    (check-every-path
     (gaussian-by-hand covariance-type '(0.5 0.5) '((0.9 0.1) (0.2 0.8)) '((0) (5)) covariances)
     (apply column rows)
     (for/list ([x (in-list rows)])
       (list (normal-density x 0) (normal-density x 5))))
    (check-every-path (mixture-by-hand covariance-type
                                       '(0.5 0.5)
                                       '((0.9 0.1) (0.2 0.8))
                                       '((0.25 0.75) (1 0))
                                       '(((0) (3)) ((5) (2)))
                                       (list covariances covariances))
                      (apply column rows)
                      (for/list ([x (in-list rows)])
                        (list (+ (* 0.25 (normal-density x 0)) (* 0.75 (normal-density x 3)))
                              (normal-density x 5))))))

(test-case "the values of a scored, decoded and predicted sequence are those worked out before"
  (match-define (list path _ best _ score) (answers (dice) throws))
  (check-equal? path (->data throws))
  (check-within (list score best) '(-8.7518523693 -10.0524248999) 1e-9))

(define (by-mean m)
  (match-define (list startprob transmat means variances) (parameters m))
  (define order
    (match means
      [(list (list a) (list b))
       (if (< a b)
           '(0 1)
           '(1 0))]))
  (define (ordered xs)
    (permuted order xs))
  (list (ordered startprob) (ordered (map ordered transmat)) (ordered means) (ordered variances)))

(test-case "the manual's fit of ten steps has the values worked out before"
  (define moves (gaussian-hmm-fit steps #:n-components 2))
  (match-define (list startprob transmat means variances) (by-mean moves))
  (check-within startprob '(1.0 0.0) 1e-9)
  (check-within transmat '((2/3 1/3) (1/3 2/3)) 1e-9)
  (check-within means '((0.5) (10.25)) 1e-9)
  (check-within variances '((0.250001) (0.187501)) 1e-9)
  (check-true (gaussian-hmm-result-converged moves))
  (check-equal? (n-iter-of moves) 3)
  (check-within (log-likelihood-of moves) -12.4111768962 1e-9)
  (check-within (hmm-score moves steps #:lengths '(6 4)) -11.3125646076 1e-9)
  (match-define (list _ (list (list lower _) (list _ upper)) _ _)
    (by-mean (gaussian-hmm-fit steps #:n-components 2 #:lengths '(6 4))))
  (check-within (list lower upper) '(2/3 1) 1e-9))

(define (check-moments covariance-type m groups)
  (match-define (list _ _ means covariances) (parameters m))
  (check-near-largest means
                      (for/list ([rows (in-list groups)])
                        (map mean (apply map list rows)))
                      1e-12)
  (define wanted (map (lambda (rows) (with-reg-covar (covariance-of rows))) groups))
  (check-near-largest covariances
                      (case covariance-type
                        [(diag) (map diagonal-of wanted)]
                        [else wanted])
                      1e-12))

(test-case "a model of one state is certain of it and has the mean and covariance of all rows"
  (define X (noise 50 3))
  (for ([covariance-type (in-list both-types)])
    (define m (gaussian-hmm-fit X #:covariance-type covariance-type))
    (match-define (list startprob transmat _ _) (parameters m))
    (check-equal? (list startprob transmat) '((1.0) ((1.0))))
    (check-moments covariance-type m (list (->data X))))
  (match-define (list startprob transmat (list shares))
    (parameters (categorical-hmm-fit (symbols 0 2 2 0 2))))
  (check-equal? (list startprob transmat) '((1.0) ((1.0))))
  (check-within shares '(0.4 0.0 0.6) 1e-15))

(test-case "reg-covar adds itself to every variance and to nothing else"
  (define X (load-iris))
  (for ([covariance-type (in-list both-types)]
        [wanted (in-list
                 '(((0.25 0.0 0.0 0.0) (0.0 0.25 0.0 0.0) (0.0 0.0 0.25 0.0) (0.0 0.0 0.0 0.25))
                   (0.25 0.25 0.25 0.25)))])
    (define start (gaussian-hmm-fit X #:n-components 3 #:covariance-type covariance-type #:n-iter 0))
    (define (covariances reg-covar)
      (match-define (list _ _ _ covariances)
        (parameters (gaussian-hmm-fit X #:warm-start start #:n-iter 1 #:reg-covar reg-covar)))
      covariances)
    (define added
      (for/list ([with (in-list (covariances 0.25))]
                 [without (in-list (covariances 0))])
        (case covariance-type
          [(diag) (map - with without)]
          [else (map (lambda (a b) (map - a b)) with without)])))
    (for ([got (in-list added)])
      (check-within got wanted 1e-12))))

(test-case "a row's probabilities are from 0 to 1 and add up to 1"
  (for-each-start (lambda (start X lengths)
                    (for ([row (in-list (->data (hmm-predict-proba start X #:lengths lengths)))])
                      (check-true (andmap (lambda (p) (<= 0.0 p 1.0)) row))
                      (check-within (sum row) 1.0 1e-10)))))

(define (counted transitions)
  (map (lambda (row) (map (lambda (n) (exact->inexact (/ n (sum row)))) row)) transitions))

(test-case "a fit to known states counts them, and measures each state's rows"
  (define X (load-iris))
  (define species (vector->list (dataset-table-column (load-dataset-table 'iris) "species")))
  (define kinds (remove-duplicates species))
  (define states (apply symbols (map (lambda (s) (index-of kinds s)) species)))
  (define groups
    (for/list ([kind (in-list kinds)])
      (for/list ([row (in-list (->data X))]
                 [s (in-list species)]
                 #:when (equal? s kind))
        row)))
  (for ([covariance-type (in-list both-types)])
    (define m
      (gaussian-hmm-fit X
                        #:states states
                        #:lengths '(50 60 40)
                        #:n-components 3
                        #:covariance-type covariance-type))
    (match-define (list startprob transmat _ _) (parameters m))
    (check-equal? startprob (map exact->inexact '(1/3 1/3 1/3)))
    (check-equal? transmat (counted '((49 0 0) (0 49 1) (0 0 48))))
    (check-moments covariance-type m groups)
    (check-equal? (gaussian-hmm-result-converged m) #t)
    (check-equal? (n-iter-of m) 0)))

(test-case "a fit to known states and symbols has their shares, to the bit"
  (define X (symbols 0 2 2 1 0 2 0))
  (define states (symbols 0 0 1 0 0 1 1))
  (define (fit lengths)
    (parameters (categorical-hmm-fit X #:states states #:lengths lengths #:n-components 2)))
  (define shares (counted '((2 1 1) (1 0 2))))
  (check-equal? (fit #f) (list '(1.0 0.0) (counted '((2 2) (1 1))) shares))
  (check-equal? (fit '(3 4)) (list '(1.0 0.0) (counted '((2 2) (0 1))) shares)))

(test-case "a known state that no row follows is left for every state alike"
  (match-define (list startprob transmat _)
    (parameters (categorical-hmm-fit (symbols 0 0 1) #:states (symbols 0 0 1) #:n-components 2)))
  (check-equal? (list startprob transmat) '((1.0 0.0) ((0.5 0.5) (0.5 0.5)))))

(test-case "random-state, tol and n-iter change nothing when the states are known"
  (define states (symbols 0 0 0 1 1 1 0 0 0 1))
  (define (fit . options)
    (parameters (keyword-apply gaussian-hmm-fit
                               '(#:n-iter #:random-state #:tol)
                               options
                               (list steps)
                               #:n-components 2
                               #:states states)))
  (check-equal? (fit 10 0 1e-2) (fit 0 7 1.0)))

(test-case "the log-likelihood of a fit is its score of the fitted rows"
  (define (check-scored m X lengths)
    (check-relative (list (log-likelihood-of m)) (list (hmm-score m X #:lengths lengths)) 1e-12))
  (for-each-start
   (lambda (start X lengths)
     (define fit (fit-like start))
     (define states (hmm-predict start X #:lengths lengths))
     (check-scored start X #f)
     (check-scored (fit X #:lengths lengths #:warm-start start #:n-iter 3) X lengths)
     (check-scored (fit X #:lengths lengths #:warm-start start #:n-iter 100 #:tol 0.1) X lengths)
     (check-scored (fit X #:lengths lengths #:states states #:n-components 3) X lengths))))

(define (sampled m count seed)
  (define-values (drawn states) (hmm-sample m count #:random-state seed))
  (list (->data drawn) (->data states)))

(define (two-states startprob transmat)
  (list
   (gaussian-by-hand 'full startprob transmat '((0 0) (5 1)) '(((4 3) (3 9)) ((1 -1/2) (-1/2 2))))
   (gaussian-by-hand 'diag startprob transmat '((0 0) (5 1)) '((4 9) (1 2)))
   (mixture-by-hand 'diag
                    startprob
                    transmat
                    '((0.5 0.5) (0.25 0.75))
                    '(((0 0) (9 9)) ((5 1) (5 5)))
                    '(((4 9) (1 1)) ((1 2) (1 1))))
   (categorical-by-hand startprob transmat '((0.5 0.3 0.2) (0 0.25 0.75)))))

(test-case "a seed draws the same rows and states again, and another seed others"
  (for ([m (in-list (two-states '(0.5 0.5) '((0.9 0.1) (0.2 0.8))))])
    (check-equal? (sampled m 50 0) (sampled m 50 0))
    (check-not-equal? (sampled m 50 0) (sampled m 50 1))
    (define-values (drawn states) (hmm-sample m))
    (check-equal? (list (->data drawn) (->data states)) (sampled m 1 0))))

(define (share-of wanted? xs)
  (exact->inexact (mean (map (lambda (x) (if (wanted? x) 1 0)) xs))))

(define (check-share got want count)
  (check-standard-error got want (sqrt (* want (- 1 want))) count))

(test-case "a sample starts in the states as often as startprob says"
  (for ([m (in-list (two-states '(0.25 0.75) '((0.9 0.1) (0.2 0.8))))])
    (define firsts
      (for/list ([seed (in-range 200)])
        (match-define (list _ (list state)) (sampled m 1 seed))
        state))
    (check-share (share-of (lambda (s) (= s 1)) firsts) 0.75 200)))

(define (drawn-in state drawn states)
  (for/list ([row (in-list drawn)]
             [s (in-list states)]
             #:when (= s state))
    row))

(define (check-moments-of centre spread drawn)
  (define count (length drawn))
  (define variances (diagonal-of spread))
  (for ([middle (in-list centre)]
        [xs (in-list (apply map list drawn))]
        [variance (in-list variances)])
    (check-standard-error (mean xs) middle (sqrt variance) count))
  (for ([got-row (in-list (covariance-of drawn))]
        [row (in-list spread)]
        [a (in-list variances)])
    (for ([got (in-list got-row)]
          [covariance (in-list row)]
          [b (in-list variances)])
      (check-standard-error got covariance (sqrt (+ (* a b) (sqr covariance))) count))))

;; Of diagonal components.
(define (moments-of-mixture shares centres spreads)
  (define (expected vs)
    (sum (map * shares vs)))
  (define centre (map expected (apply map list centres)))
  (define offsets
    (for/list ([c (in-list centres)])
      (map - c centre)))
  (define spread
    (for/list ([a (in-list (apply map list offsets))]
               [variances (in-list (apply map list spreads))]
               [i (in-naturals)])
      (for/list ([b (in-list (apply map list offsets))]
                 [j (in-naturals)])
        (+ (expected (map * a b))
           (if (= i j)
               (expected variances)
               0)))))
  (values centre spread))

(define (check-emission m state drawn)
  (match (parameters m)
    [(list _ _ emissionprob)
     (for ([(share symbol) (in-indexed (list-ref emissionprob state))])
       (check-share (share-of (lambda (x) (= x symbol)) drawn) share (length drawn)))]
    [(list _ _ means covariances)
     (define spread
       (match (list-ref covariances state)
         [(and rows (cons (? list?) _)) rows]
         [(list a b) (list (list a 0) (list 0 b))]))
     (check-moments-of (list-ref means state) spread drawn)]
    [(list _ _ weights means variances)
     (match-define (list shares centres spreads)
       (for/list ([of-states (in-list (list weights means variances))])
         (list-ref of-states state)))
     (define-values (centre spread) (moments-of-mixture shares centres spreads))
     (check-moments-of centre spread drawn)]))

(test-case "a long sample has the model's transitions, means, covariances and shares"
  (define transmat '((0.9 0.1) (0.2 0.8)))
  (for ([m (in-list (two-states '(0.5 0.5) transmat))])
    (match-define (list drawn states) (sampled m 100000 0))
    (match-define (cons _ after) states)
    (for ([(chances state) (in-indexed transmat)])
      (define next
        (for/list ([s (in-list states)]
                   [n (in-list after)]
                   #:when (= s state))
          n))
      (match-define (list _ chance) chances)
      (check-share (share-of (lambda (n) (= n 1)) next) chance (length next))
      (check-emission m state (drawn-in state drawn states)))))

(define pair-code
  (match-lambda
    [(list a b) (+ (* 3 a) b)]))

(test-case "a transition of probability 0 is never taken"
  (define m (categorical-by-hand '(0 1 0) '((0 1 0) (0.5 0 0.5) (0.7 0.3 0)) '((1) (1) (1))))
  (match-define (list _ states) (sampled m 10000 0))
  (match-define (cons first after) states)
  (check-equal? first 1)
  (define taken
    (for/list ([from (in-list states)]
               [to (in-list after)])
      (list from to)))
  (check-equal? (sort (remove-duplicates taken) < #:key pair-code) '((0 1) (1 0) (1 2) (2 0) (2 1))))

(test-case "a symbol or first state of probability 0 is never drawn, though the others add up to more"
  (define over '(0.5 0.500000001 0))
  (define m (categorical-by-hand over '((1 0 0) (0 1 0) (0 0 1)) (list over over over)))
  (for ([seed (in-range 50)])
    (match-define (list drawn states) (sampled m 20 seed))
    (check-false (memv 2 drawn))
    (check-false (memv 2 states))))
