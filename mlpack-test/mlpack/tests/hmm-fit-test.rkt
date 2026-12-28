#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in racket/list append* drop split-at-right take)
         (only-in racket/match match match-define match-define-values match-lambda)
         rackunit
         (only-in "private/hmms.rkt"
                  answers
                  categorical-by-hand
                  check-converged-as
                  check-parameters-near
                  continued
                  drawn-symbols
                  fields
                  fit-like
                  for-each-start
                  gaussian-by-hand
                  log-likelihood-of
                  mixture-by-hand
                  n-iter-of
                  parameters
                  permuted
                  steps
                  symbols)
         (only-in "private/laws.rkt" check-threads-agree noise)
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/twin.rkt" check-relative))

(test-case "the log-likelihood never falls from step to step"
  (for-each-start (lambda (start X lengths)
                    (define likelihoods
                      (for/list ([n-iter (in-range 25)])
                        (log-likelihood-of (continued start X lengths n-iter))))
                    (for ([before (in-list likelihoods)]
                          [after (in-list (cdr likelihoods))])
                      (check >= after (- before 1e-9))))))

(test-case "three fits of 4 steps, each from the last, are one of 12"
  (for-each-start (lambda (start X lengths)
                    (define in-parts
                      (for/fold ([m start]) ([_ (in-range 3)])
                        (continued m X lengths 4)))
                    (check-parameters-near in-parts (continued start X lengths 12) 1e-12))))

(test-case "a fit of no steps gives its start back to the bit, scored but not converged"
  (for-each-start (lambda (start X lengths)
                    (define same (continued start X lengths 0))
                    (check-equal? (parameters same) (parameters start))
                    (check-converged-as same #f 0)
                    (check-relative (list (log-likelihood-of same))
                                    (list (hmm-score start X #:lengths lengths))
                                    1e-14))))

(test-case "without a start a fit begins at the centres of k-means"
  (match-define (list _ _ means variances)
    (parameters (gaussian-hmm-fit steps #:n-components 2 #:n-iter 0)))
  (check-within (sort (append* means) <) '(0.5 10.25) 1e-12)
  (check-within (sort (append* variances) <) '(0.187501 0.250001) 1e-12))

(test-case "a fit of 1,500 steps, past mlpack's limit of 1,000, is fifteen of 100"
  (define X (drawn-symbols 400 6))
  (define start (categorical-hmm-fit X #:n-components 3 #:n-iter 0))
  (define whole (continued start X #f 1500))
  (check-converged-as whole #f 1500)
  (define in-parts
    (for/fold ([m start]) ([_ (in-range 15)])
      (continued m X #f 100)))
  (check-parameters-near whole in-parts 1e-9))

(define covariance-type-of
  (match-lambda
    [(or (gaussian-hmm-result #:covariances (? host-matrix?))
         (gmm-hmm-result #:covariances (cons (? host-matrix?) _)))
     'diag]
    [_ 'full]))

(define (made-like m parameters)
  (match m
    [(? categorical-hmm-result?) (apply categorical-by-hand parameters)]
    [(? gaussian-hmm-result?) (apply gaussian-by-hand (covariance-type-of m) parameters)]
    [_ (apply mixture-by-hand (covariance-type-of m) parameters)]))

(define (with-states-in order m)
  (define (ordered xs)
    (permuted order xs))
  (match-define (list* startprob transmat of-states) (parameters m))
  (made-like m (list* (ordered startprob) (ordered (map ordered transmat)) (map ordered of-states))))

(test-case "a start with its states in another order gives them back in that order"
  (define order '(2 0 1))
  (for-each-start (lambda (start X lengths)
                    (check-parameters-near (continued (with-states-in order start) X lengths 5)
                                           (with-states-in order (continued start X lengths 5))
                                           1e-12))))

(define (like X rows)
  (if (host-matrix? X)
      (list*->host-matrix rows)
      (apply symbols rows)))

(define (in-sequences X lengths)
  (for/fold ([sequences '()]
             [rows (->data X)]
             #:result (reverse sequences))
            ([n (in-list lengths)])
    (values (cons (take rows n) sequences) (drop rows n))))

(test-case "the order of the sequences does not matter, nor does giving each twice"
  (for-each-start (lambda (start X lengths)
                    (define sequences (in-sequences X lengths))
                    (define wanted (continued start X lengths 5))
                    (for ([again (in-list (list (reverse sequences) (append sequences sequences)))])
                      (check-parameters-near
                       (continued start (like X (append* again)) (map length again) 5)
                       wanted
                       1e-11)))))

(test-case "a probability of 0 in a start stays 0 where rows leave the state"
  (define rows (list*->host-matrix (map list '(0 1 0 5 6 5 10 11 10))))
  (define m
    (gaussian-by-hand 'diag
                      '(1 0 0)
                      '((0.5 0.5 0) (0 0.5 0.5) (0 0 1))
                      '((0) (5) (10))
                      '((4) (4) (4))))
  (match-define (list startprob transmat _ _) (parameters (continued m rows #f 100)))
  (check-equal? startprob '(1.0 0.0 0.0))
  (match-define (list (list _ _ first->last)
                      (list second->first _ _)
                      (list last->first last->second last->last))
    transmat)
  (check-equal? (list first->last second->first last->first last->second last->last)
                '(0.0 0.0 0.0 0.0 1.0)))

(test-case "a state that no row leaves is followed by every state alike, whatever its start says"
  (define start
    (categorical-by-hand '(1 0 0) '((0.5 0.5 0) (0 0.5 0.5) (0 0 1)) '((1 0 0) (0 1 0) (0 0 1))))
  (define third '(1/3 1/3 1/3))
  (for ([n-iter (in-list '(1 10))])
    (define left (parameters (continued start (symbols 0 0 1 1 2 2) #f n-iter)))
    (check-equal? left (parameters start))
    (match-define (list _ transmat _) (parameters (continued start (symbols 0 0 1 1 2) #f n-iter)))
    (check-within transmat (list '(0.5 0.5 0.0) '(0.0 0.5 0.5) third) 1e-15)))

(test-case "rows 128 times as large give means 128 times as large, and covariances 16,384 times"
  (define (scaled k v)
    (if (list? v)
        (map (lambda (x) (scaled k x)) v)
        (* k v)))
  (define (enlarged m)
    (match-define-values (others (list means covariances)) (split-at-right (parameters m) 2))
    (made-like m (append others (list (scaled 128 means) (scaled 16384 covariances)))))
  (for-each-start (lambda (start X lengths)
                    (unless (categorical-hmm-result? start)
                      (define larger
                        (continued (enlarged start) (like X (scaled 128 (->data X))) lengths 10))
                      (define plain (continued start X lengths 10))
                      (check-parameters-near larger (enlarged plain) 1e-12)
                      (check-within (log-likelihood-of larger)
                                    (- (log-likelihood-of plain) (* 150 4 (log 128)))
                                    1e-9)))))

(test-case "sequences scored together are the sum of each alone, with the same bits elsewhere"
  (for-each-start
   (lambda (start X lengths)
     (define alone
       (for/list ([rows (in-list (in-sequences X lengths))])
         (answers start (like X rows))))
     (match-define (list path probabilities best decoded score) (answers start X lengths))
     (match-define (list paths each-probabilities bests decodeds scores) (apply map list alone))
     (check-equal? path (append* paths))
     (check-equal? decoded (append* decodeds))
     (check-equal? probabilities (append* each-probabilities))
     (check-relative (list best score) (list (apply + bests) (apply + scores)) 1e-14))))

(test-case "one seed gives the same bits on any threads, and side by side"
  (define X (noise 5000 10))
  (check-threads-agree
   (lambda ()
     (for/list ([m (in-list
                    (list
                     (gaussian-hmm-fit X #:n-components 4 #:covariance-type 'full #:random-state 3)
                     (gmm-hmm-fit X #:n-components 4 #:n-mix 2 #:random-state 3)))])
       (define-values (rows states) (hmm-sample m 100 #:random-state 3))
       (list (fields m) (answers m X) (->data rows) (->data states))))
   #:check check-equal?
   #:threads '(1 2 8)))

(test-case "another seed starts from other transitions and other shares"
  (define (start-from seed)
    (parameters
     (categorical-hmm-fit (symbols 0 1 2 1) #:n-components 2 #:n-iter 0 #:random-state seed)))
  (for ([one (in-list (start-from 0))]
        [other (in-list (start-from 1))])
    (check-not-equal? one other)))

(test-case "a fit leaves its data, states and start as they were, and an answer its model"
  (for-each-start (lambda (start X lengths)
                    (define states (hmm-predict start X #:lengths lengths))
                    (define given (map ->data (list X states (fields start))))
                    (continued start X lengths 3)
                    ((fit-like start) X #:states states #:n-components 3)
                    (answers start X lengths)
                    (hmm-sample start 5)
                    (check-equal? (map ->data (list X states (fields start))) given))))

(test-case "parameters fit as the keywords do, and a keyword beside them wins"
  (define gaussian
    (gaussian-hmm-params #:n-components 2
                         #:covariance-type 'full
                         #:tol 1e-6
                         #:reg-covar 1e-3
                         #:n-iter 4
                         #:random-state 1))
  (define (gaussian-by-keyword n-iter)
    (fields (gaussian-hmm-fit steps
                              #:n-components 2
                              #:covariance-type 'full
                              #:tol 1e-6
                              #:reg-covar 1e-3
                              #:n-iter n-iter
                              #:random-state 1)))
  (check-equal? (fields (gaussian-hmm-fit steps #:params gaussian)) (gaussian-by-keyword 4))
  (check-equal? (fields (gaussian-hmm-fit steps #:params gaussian #:n-iter 2))
                (gaussian-by-keyword 2))
  (define mixture (gmm-hmm-params #:n-components 2 #:n-mix 2 #:n-iter 3 #:tol 0 #:reg-covar 0.5))
  (check-equal?
   (fields (gmm-hmm-fit steps #:params mixture #:n-mix 3))
   (fields (gmm-hmm-fit steps #:n-components 2 #:n-mix 3 #:n-iter 3 #:tol 0 #:reg-covar 0.5)))
  (define X (symbols 0 1 2 1 0 0 2 1))
  (define categorical (categorical-hmm-params #:n-components 2 #:n-features 4 #:n-iter 3 #:tol 0))
  (check-equal? (fields (categorical-hmm-fit X #:params categorical))
                (fields (categorical-hmm-fit X #:n-components 2 #:n-features 4 #:n-iter 3 #:tol 0))))

(test-case "parameters made with a start take the states of the start"
  (for-each-start (lambda (start X _lengths)
                    (define-values (fit params)
                      (match start
                        [(? gaussian-hmm-result?) (values gaussian-hmm-fit gaussian-hmm-params)]
                        [(? gmm-hmm-result?) (values gmm-hmm-fit gmm-hmm-params)]
                        [_ (values categorical-hmm-fit categorical-hmm-params)]))
                    (define made (params #:warm-start start #:n-iter 2))
                    (check-equal? (hash-ref made 'n-components) 3)
                    (check-equal? (fields (fit X #:params made))
                                  (fields (fit X #:warm-start start #:n-iter 2))))))

(test-case "a tolerance above every likelihood stops a fit after 2 steps"
  (for-each-start (lambda (start X lengths)
                    (check-converged-as (continued start X lengths 10 #:tol 1e308) #t 2))))

(test-case "a fit that reaches its limit has not converged, and one more step may show it"
  (for-each-start
   (lambda (start X lengths)
     (define free (continued start X lengths 500 #:tol 0.1))
     (define needed (n-iter-of free))
     (check-converged-as free #t needed)
     (check-converged-as (continued start X lengths needed #:tol 0.1) #t needed)
     (check-converged-as (continued start X lengths (sub1 needed) #:tol 0.1) #f (sub1 needed)))))
