#lang racket/base

(require (only-in datasets/core dataset-table-names load-dataset-table)
         mlpack/core
         mlpack/mixture
         (only-in mlpack/table table->host-matrix)
         (only-in racket/list append-map first make-list remove-duplicates second split-at-right)
         (only-in racket/match match-define match-define-values)
         rackunit
         (only-in "private/gaussian-fields.rkt" both-types column)
         (only-in "private/hmms.rkt"
                  check-converged-as
                  check-parameters-near
                  continued
                  fields
                  load-iris
                  log-likelihood-of
                  mixture-by-hand
                  n-iter-of
                  parameters
                  symbols)
         (only-in "private/laws.rkt" mean noise)
         (prefix-in mixture: (only-in "private/mixtures.rkt" fields parameters))
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/moments.rkt" check-standard-error)
         (only-in "private/twin.rkt" check-near-largest check-relative))

(define pairs (column 0 4 0 4 20 24 20 24 0 4))

(define (line-spreads covariance-type variances)
  (for/list ([variance (in-list variances)])
    (case covariance-type
      [(diag) (list variance)]
      [else (list (list variance))])))

(test-case "the manual's two states of two values each have the values worked out before"
  (define mixed (gmm-hmm-fit pairs #:n-components 2 #:n-mix 2))
  (match-define (list startprob transmat weights means variances) (parameters mixed))
  (check-equal?
   (sort (map (lambda (centres) (sort (append-map values centres) <)) means) < #:key first)
   '((0.0 4.0) (20.0 24.0)))
  (check-within weights '((0.5 0.5) (0.5 0.5)) 1e-12)
  (check-equal? variances (make-list 2 '((1e-6) (1e-6))))
  (check-equal? (sort startprob <) '(0.0 1.0))
  (check-within (sort (append-map values transmat) <) '(0.2 0.25 0.75 0.8) 1e-12)
  (check-converged-as mixed #t 3)
  (check-relative (list (log-likelihood-of mixed)) '(48.2053429560) 1e-9)
  (match-define (list low _ _ _ high _ _ _ _ _) (->data (hmm-predict mixed pairs)))
  (check-equal? (->data (hmm-predict mixed pairs)) (list low low low low high high high high low low))
  (check-not-equal? low high))

(test-case "a model of one state is the mixture of all rows, step for step"
  (define X (load-iris))
  (for ([covariance-type (in-list both-types)])
    (define (mixture-after n-iter #:warm-start [start #f])
      (gaussian-mixture-fit X
                            #:n-components 3
                            #:covariance-type covariance-type
                            #:warm-start start
                            #:tol 0
                            #:reg-covar 0
                            #:max-iter n-iter))
    (define mixture-start (mixture-after 0))
    (define start
      (apply mixture-by-hand
             covariance-type
             '(1)
             '((1))
             (map list (mixture:parameters mixture-start))))
    (for ([n-iter (in-list '(0 1 10))])
      (define fitted (continued start X #f n-iter))
      (define mixture (mixture-after n-iter #:warm-start mixture-start))
      (match-define (list* startprob transmat of-states) (parameters fitted))
      (check-equal? (list startprob transmat) '((1.0) ((1.0))))
      (for ([got (in-list of-states)]
            [want (in-list (mixture:parameters mixture))])
        (check-near-largest got (list want) 1e-12))
      (check-relative (list (log-likelihood-of fitted))
                      (list (* 150 (gaussian-mixture-result-lower-bound mixture)))
                      1e-12))))

(test-case "states of one component are those of a fit of single Gaussians"
  (define X (load-iris))
  (for ([covariance-type (in-list both-types)])
    (define single (gaussian-hmm-fit X #:n-components 3 #:covariance-type covariance-type #:n-iter 0))
    (define (with-one-each m)
      (match-define (list startprob transmat means covariances) (parameters m))
      (mixture-by-hand covariance-type
                       startprob
                       transmat
                       (make-list 3 '(1))
                       (map list means)
                       (map list covariances)))
    (check-parameters-near
     (gmm-hmm-fit X #:n-components 3 #:covariance-type covariance-type #:n-iter 0)
     (with-one-each single)
     0)
    (for ([n-iter (in-list '(1 10))])
      (check-parameters-near (continued (with-one-each single) X '(50 60 40) n-iter)
                             (with-one-each (continued single X '(50 60 40) n-iter))
                             1e-12))))

(define (rows-in state X states)
  (list*->host-matrix (for/list ([row (in-list (->data X))]
                                 [s (in-list states)]
                                 #:when (= s state))
                        row)))

(test-case "a fit to known states gives each the mixture of its rows, to the bit"
  (define X (load-iris))
  (define states
    (for/list ([row (in-range 150)])
      (quotient row 50)))
  (for* ([covariance-type (in-list both-types)]
         [tol (in-list '(0 1e-2 1e308))])
    (define fitted
      (gmm-hmm-fit X
                   #:states (apply symbols states)
                   #:n-components 3
                   #:n-mix 2
                   #:covariance-type covariance-type
                   #:tol tol
                   #:n-iter 12
                   #:random-state 5))
    (define alone
      (for/list ([state (in-range 3)])
        (gaussian-mixture-fit (rows-in state X states)
                              #:n-components 2
                              #:covariance-type covariance-type
                              #:tol tol
                              #:max-iter 12
                              #:random-state 5)))
    (match-define (list* startprob transmat of-states) (parameters fitted))
    (check-equal? startprob '(1.0 0.0 0.0))
    (check-equal? transmat '((0.98 0.02 0.0) (0.0 0.98 0.02) (0.0 0.0 1.0)))
    (check-equal? of-states (apply map list (map mixture:parameters alone)))
    (check-converged-as fitted
                        (andmap gaussian-mixture-result-converged alone)
                        (apply max (map gaussian-mixture-result-n-iter alone)))))

(test-case "the fit to known states has converged only if every state's has"
  (define X (column 0 1 0 1 0 1 0 1 0 1 1.5 2 3 2.5 4 5))
  (for ([slow (in-list '(0 1))])
    (define states (append (make-list 2 (- 1 slow)) (make-list 14 slow)))
    (define (fit n-iter)
      (gmm-hmm-fit X
                   #:states (apply symbols states)
                   #:n-components 2
                   #:n-mix 2
                   #:n-iter n-iter
                   #:tol 1e-9))
    (define needed (n-iter-of (fit 500)))
    (check > needed 3)
    (check-converged-as (fit needed) #t needed)
    (check-converged-as (fit 3) #f 3)))

(test-case "a fit never loses likelihood on data where mlpack's own training does"
  (define table (load-dataset-table 'wine))
  (define X (table->host-matrix table #:columns (remove "cultivar" (dataset-table-names table))))
  (for ([covariance-type (in-list both-types)])
    (define start
      (gmm-hmm-fit X
                   #:n-components 3
                   #:n-mix 2
                   #:covariance-type covariance-type
                   #:reg-covar 0.1
                   #:n-iter 0
                   #:random-state 2))
    (for/fold ([m start]) ([_ (in-range 15)])
      (define next (continued m X #f 1))
      (check >= (log-likelihood-of next) (- (log-likelihood-of m) 1e-8))
      next)))

(test-case "a component of weight 0 stays at 0 and keeps its mean, while the others fit"
  (define X (list*->host-matrix '((0) (1) (0) (9) (10) (9) (10) (1) (0))))
  (for ([covariance-type (in-list both-types)])
    (define start
      (mixture-by-hand covariance-type
                       '(0.5 0.5)
                       '((0.5 0.5) (0.5 0.5))
                       '((0.5 0.5) (1 0))
                       '(((0) (1)) ((9) (3)))
                       (list (line-spreads covariance-type '(1 1))
                             (line-spreads covariance-type '(1 7)))))
    (match-define (list _ _ (list _ weights) (list _ means) (list _ spreads))
      (parameters (continued start X #f 5)))
    (check-equal? weights '(1.0 0.0))
    (check-equal? (second means) '(3.0))
    (check-equal? (second spreads) (second (line-spreads covariance-type '(1.0 7.0))))
    (check-within (first means) '(9.5) 1e-6)))

(test-case "a component that reaches no row gets weight 0, and keeps its mean and variance"
  (for ([covariance-type (in-list both-types)])
    (define spreads (line-spreads covariance-type '(1.0 2.0)))
    (define start
      (mixture-by-hand covariance-type '(1) '((1)) '((0.5 0.5)) '(((0) (1e200))) (list spreads)))
    (match-define (list _ _ (list weights) (list (list _ far)) (list (list _ spread)))
      (parameters (continued start (column 0 1 0 1 2) #f 1)))
    (check-equal? (list weights far spread) (list '(1.0 0.0) '(1e200) (second spreads)))))

(test-case "a state that no row is in keeps its mixture to the bit"
  (define X (list*->host-matrix '((1 2) (2 1) (0 1) (1 0) (2 2))))
  (for ([covariance-type (in-list both-types)]
        [unit (in-list '(((2 1) (1 3)) (2 3)))])
    (define start
      (mixture-by-hand covariance-type
                       '(1 0)
                       '((1 0) (0.5 0.5))
                       '((0.5 0.5) (0.3 0.7))
                       '(((1 1) (2 2)) ((1 0) (7 8)))
                       (list (list unit unit) (list unit unit))))
    (define (second-state m)
      (match-define (list* _ (list _ transitions) of-states) (parameters m))
      (cons transitions (map second of-states)))
    (for ([n-iter (in-list '(1 6))])
      (define fitted (continued start X #f n-iter))
      (check-equal? (second-state fitted) (second-state start))
      (check-equal? (n-iter-of (continued fitted X #f 2)) 2))))

(test-case "a cluster of fewer rows than components gives one for each, and the rest weight 0"
  (define X (column 0 1 2 3 4 5 1000 1003 1 2 3))
  (for ([covariance-type (in-list both-types)])
    (define start
      (gmm-hmm-fit X
                   #:n-components 2
                   #:n-mix 4
                   #:covariance-type covariance-type
                   #:reg-covar 0.5
                   #:n-iter 0))
    (match-define (list _ _ weights means spreads) (parameters start))
    (define far
      (for/first ([centres (in-list means)]
                  [state (in-naturals)]
                  #:when (> (first (first centres)) 100))
        state))
    (define (of-far of-states)
      (list-ref of-states far))
    (check-equal? (of-far weights) '(0.5 0.5 0.0 0.0))
    (define (values-of v)
      (if (list? v)
          (values-of (first v))
          v))
    (check-equal? (sort (map values-of (of-far means)) <) '(1000.0 1001.5 1001.5 1003.0))
    (check-equal? (map values-of (of-far spreads)) '(0.5 0.5 2.75 2.75))
    (define fitted (gmm-hmm-fit X #:warm-start start #:n-iter 5))
    (match-define (list _ _ fitted-weights _ _) (parameters fitted))
    (check-within (sort (of-far fitted-weights) <) '(0.0 0.0 0.5 0.5) 1e-9)))

(test-case "more states or components than distinct rows still give a model"
  (for* ([covariance-type (in-list both-types)]
         [X (in-list (list (column 0 0 0 5) (column 3 3 3 3)))]
         [n-components (in-list '(1 3 4))]
         [n-mix (in-list '(1 2 4))]
         [n-iter (in-list '(0 3))])
    (define fitted
      (gmm-hmm-fit X
                   #:n-components n-components
                   #:n-mix n-mix
                   #:covariance-type covariance-type
                   #:n-iter n-iter))
    (check-equal? (fields (gmm-hmm-fit X #:warm-start fitted #:n-iter 0))
                  (list* (append (parameters fitted) (list #f 0 (log-likelihood-of fitted)))))
    (check-true (rational? (hmm-score fitted X)))))

(test-case "reg-covar adds itself to every variance of every component and to nothing else"
  (define X (load-iris))
  (for ([covariance-type (in-list both-types)])
    (define start
      (gmm-hmm-fit X #:n-components 3 #:n-mix 2 #:covariance-type covariance-type #:n-iter 0))
    (define (after-a-step reg-covar)
      (parameters (gmm-hmm-fit X #:warm-start start #:n-iter 1 #:reg-covar reg-covar)))
    (match-define-values (with (list with-spreads)) (split-at-right (after-a-step 0.25) 1))
    (match-define-values (without (list without-spreads)) (split-at-right (after-a-step 0) 1))
    (check-equal? with without)
    (define (raised spread)
      (for/list ([(row i) (in-indexed spread)])
        (if (list? row)
            (for/list ([(v j) (in-indexed row)])
              (if (= i j)
                  (+ v 0.25)
                  v))
            (+ row 0.25))))
    (check-within with-spreads
                  (map (lambda (of-state) (map raised of-state)) without-spreads)
                  1e-12)))

(define (sampled m count seed)
  (define-values (drawn states) (hmm-sample m count #:random-state seed))
  (list (->data drawn) (->data states)))

(test-case "a state's rows come from its components as often as the weights say"
  (define shares '((0.25 0.75) (0.6 0.4)))
  (define centres '(((0) (100)) ((1000) (1100))))
  (for ([covariance-type (in-list both-types)])
    (define spreads (line-spreads covariance-type '(4 1)))
    (define m
      (mixture-by-hand covariance-type
                       '(0.5 0.5)
                       '((0.5 0.5) (0.3 0.7))
                       shares
                       centres
                       (list spreads spreads)))
    (match-define (list drawn states) (sampled m 20000 0))
    (for ([state (in-range 2)]
          [of-state (in-list shares)]
          [middles (in-list centres)])
      (define rows
        (for/list ([row (in-list drawn)]
                   [s (in-list states)]
                   #:when (= s state))
          (first row)))
      (for ([share (in-list of-state)]
            [middle (in-list middles)]
            [deviation (in-list '(2 1))])
        (define near (filter (lambda (x) (< (abs (- x (first middle))) 40)) rows))
        (check-standard-error (/ (length near) (length rows))
                              share
                              (sqrt (* share (- 1 share)))
                              (length rows))
        (check-standard-error (mean near) (first middle) deviation (length near))))))

(test-case "a component of weight 0 is never drawn, though the others add up to more than 1"
  (define m
    (mixture-by-hand 'diag '(1) '((1)) '((0.5 0.500000001 0)) '(((0) (10) (1e6))) '(((1) (1) (1)))))
  (for ([seed (in-range 50)])
    (match-define (list drawn _) (sampled m 20 seed))
    (check-true (andmap (lambda (row) (< (first row) 100)) drawn))))

(test-case "another seed starts from other components"
  (define X (noise 200 2))
  (define starts
    (for/list ([seed (in-range 5)])
      (match-define (list* _ _ of-states)
        (parameters (gmm-hmm-fit X #:n-components 2 #:n-mix 3 #:n-iter 0 #:random-state seed)))
      of-states))
  (check > (length (remove-duplicates starts)) 1))
