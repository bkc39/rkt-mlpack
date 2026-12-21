#lang racket/base

(require mlpack/core
         mlpack/tree
         (only-in racket/list argmax make-list range remove-duplicates)
         (only-in racket/match match match-define)
         (only-in racket/math nan? infinite?)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define ((at-least n) v)
  (>= v n))

(define (finite? x)
  (not (or (nan? x) (infinite? x))))

(define (first-argmax row)
  (argmax (lambda (place) (list-ref row place)) (range (length row))))

(define (settled-delta base)
  (let loop ([tries 0])
    (collect-garbage)
    (define delta (- (current-memory-use) base))
    (cond
      [(or (< delta 1000000) (>= tries 100)) delta]
      [else
       (sleep 0.05)
       (loop (add1 tries))])))

(define (column . values)
  (list*->host-matrix (map list values)))

(define (line n)
  (apply column (range n)))

(define small (noise 256 4))

(define diagonal
  (for/list ([row (in-list (host-matrix->list* small))])
    (match row
      [(list a b _ _) (if (> (+ a b) 1.0) 1 0)])))

(define queries (noise 100 4 #:seed 6))

(define six (line 6))
(define six-labels '(dry dry dry wet wet dry))

(define unanimous (/ 1.0 (+ 1.0 (exp -2.0))))

(define (weights-of fitted)
  (host-vector->list (adaboost-classifier-result-estimator-weights fitted)))

(define (probabilities fitted X)
  (host-matrix->list* (adaboost-classifier-predict-proba fitted X)))

(define (check-unanimous fitted X)
  (for ([row (in-list (probabilities fitted X))]
        [label (in-list (adaboost-classifier-predict fitted X))])
    (match-define (list class _) (adaboost-classifier-result-classes fitted))
    (define p
      (if (eqv? label class)
          unanimous
          (- 1.0 unanimous)))
    (check-close row (list p (- 1.0 p)) 1e-15)))

(define stumps (adaboost-classifier-fit small diagonal))

(test-case "a fit has its classes, columns, and a label and two probabilities per row"
  (check-equal? (adaboost-classifier-result-classes stumps) '(0 1))
  (check-equal? (adaboost-classifier-result-n-features-in stumps) 4)
  (check-equal? (length (adaboost-classifier-predict stumps queries)) 100)
  (define shares (adaboost-classifier-predict-proba stumps queries))
  (check-equal? (list (host-matrix-rows shares) (host-matrix-cols shares)) '(100 2)))

(test-case "probabilities add up to 1 and lie within those of a unanimous vote"
  (for* ([X (in-list (list queries small))]
         [row (in-list (probabilities stumps X))])
    (check-within (apply + row) 1.0 1e-15)
    (for ([p (in-list row)])
      (check-within p 0.5 (+ (- unanimous 0.5) 1e-15)))))

(test-case "labels are the first class of the largest probability"
  (for ([X (in-list (list queries small))])
    (check-equal? (adaboost-classifier-predict stumps X)
                  (for/list ([row (in-list (probabilities stumps X))])
                    (list-ref (adaboost-classifier-result-classes stumps) (first-argmax row))))))

(test-case "fifty rounds give fifty finite weights that add up to more than 0"
  (define weights (weights-of stumps))
  (check-equal? (length weights) 50)
  (for ([w (in-list weights)])
    (check-pred finite? w))
  (check-pred positive? (apply + weights)))

(test-case "two rounds on six rows are worked by hand"
  (define fitted (adaboost-classifier-fit six six-labels #:n-estimators 2))
  (check-equal? (adaboost-classifier-result-classes fitted) '(dry wet))
  (check-close (weights-of fitted) (list (log 5.0) (log 4.0)) 1e-15)
  (check-equal? (adaboost-classifier-predict fitted six) '(dry dry dry wet wet wet))
  (define q (/ 1.0 (+ 1.0 (exp (/ (* -2.0 (log 1.25)) (log 20.0))))))
  (check-close (probabilities fitted six)
               (append (make-list 3 (list unanimous (- 1.0 unanimous)))
                       (make-list 3 (list (- 1.0 q) q)))
               1e-15))

(test-case "one round is the decision tree"
  (for* ([setting (in-list '((1 gini 1) (3 entropy 1) (3 gini 20) (#f gini 0.05)))]
         [seed (in-list '(0 3))])
    (match-define (list depth criterion leaf) setting)
    (define fitted
      (adaboost-classifier-fit small
                               diagonal
                               #:n-estimators 1
                               #:max-depth depth
                               #:criterion criterion
                               #:min-samples-leaf leaf
                               #:random-state seed))
    (define tree
      (decision-tree-classifier-fit small
                                    diagonal
                                    #:max-depth depth
                                    #:criterion criterion
                                    #:min-samples-leaf leaf
                                    #:random-state seed))
    (with-check-info (['setting setting] ['seed seed])
                     (check-equal? (adaboost-classifier-predict fitted queries)
                                   (decision-tree-classifier-predict tree queries))
                     (check-unanimous fitted queries))))

(define (halves n)
  (for/list ([i (in-range n)])
    (if (< i (quotient n 2)) 0 1)))

(test-case "a tree right on every row is weighed as mlpack weighs it"
  (define eight (adaboost-classifier-fit (line 8) (halves 8)))
  (check-equal? (weights-of eight) '(2.0))
  (define ten (adaboost-classifier-fit (line 10) (halves 10)))
  (define weights (weights-of ten))
  (check-equal? (length weights) 2)
  (match-define (list perfect-but-one-ulp perfect) weights)
  (check-equal? perfect 2.0)
  (check-close (list perfect-but-one-ulp) (list (* 54 (log 2.0))) 1e-15)
  (for ([fitted (in-list (list eight ten))]
        [n (in-list '(8 10))])
    (check-equal? (adaboost-classifier-predict fitted (line n)) (halves n))
    (check-unanimous fitted (line n))))

(test-case "one class is predicted with a probability of 1"
  (define fitted (adaboost-classifier-fit (line 4) '(only only only only)))
  (check-equal? (adaboost-classifier-result-classes fitted) '(only))
  (check-equal? (weights-of fitted) '(2.0))
  (check-equal? (adaboost-classifier-predict fitted (noise 3 1)) '(only only only))
  (check-equal? (probabilities fitted (noise 3 1)) '((1.0) (1.0) (1.0))))

(test-case "a fit repeats, and the seed settles ties"
  (define again (adaboost-classifier-fit small diagonal))
  (check-equal? (weights-of again) (weights-of stumps))
  (check-equal? (probabilities again queries) (probabilities stumps queries))
  (define twins
    (list*->host-matrix (for/list ([i (in-range 8)])
                          (list i i))))
  (define (predicted seed)
    (adaboost-classifier-predict
     (adaboost-classifier-fit twins (halves 8) #:n-estimators 1 #:random-state seed)
     (list*->host-matrix '((0 7)))))
  (define predictions (map predicted (range 8)))
  (check-equal? (length (remove-duplicates predictions)) 2)
  (for ([seed (in-range 8)]
        [prediction (in-list predictions)])
    (check-equal? (predicted seed) prediction)))

(test-case "fits and predictions agree on any number of threads"
  (define (fit)
    (define fitted (adaboost-classifier-fit small diagonal))
    (list (weights-of fitted) (probabilities fitted queries)))
  (check-threads-agree fit)
  (check-threads-agree (lambda () (probabilities stumps queries)))
  (check-equal? (parameterize ([current-thread-count 1])
                  (fit))
                (parameterize ([current-thread-count 4])
                  (fit))))

(test-case "labels come back as they were given"
  (define label (string #\z))
  (define strings (adaboost-classifier-fit (line 4) (list "b" label "b" label)))
  (string-set! label 0 #\a)
  (check-equal? (adaboost-classifier-result-classes strings) '("b" "z"))
  (define found (adaboost-classifier-predict strings (column 1 2)))
  (check-equal? found '("z" "b"))
  (for ([s (in-list found)])
    (check-pred immutable? s))
  (define by-vector
    (adaboost-classifier-predict (adaboost-classifier-fit small (list->host-vector diagonal))
                                 queries))
  (check-equal? (host-vector-dtype by-vector) 'int64)
  (check-pred list? (adaboost-classifier-predict stumps queries)))

(test-case "the defaults, and params, are the keywords"
  (check-equal? (adaboost-classifier-params)
                '#hasheq((n-estimators . 50)
                         (criterion . gini)
                         (max-depth . 1)
                         (min-samples-leaf . 1)
                         (random-state . 0)))
  (define (weights-with . keywords)
    (weights-of (keyword-apply adaboost-classifier-fit
                               (map car keywords)
                               (map cdr keywords)
                               (list small diagonal))))
  (check-equal? (weights-with (cons '#:params
                                    (adaboost-classifier-params #:n-estimators 7
                                                                #:criterion 'entropy
                                                                #:max-depth 2
                                                                #:min-samples-leaf 3)))
                (weights-with (cons '#:criterion 'entropy)
                              (cons '#:max-depth 2)
                              (cons '#:min-samples-leaf 3)
                              (cons '#:n-estimators 7))))

(test-case "a fit holds its trees until it is dropped"
  (define held (adaboost-classifier-fit small diagonal #:max-depth 3))
  (define before (adaboost-classifier-predict held queries))
  (collect-garbage)
  (collect-garbage)
  (check-equal? (adaboost-classifier-predict held queries) before)
  (define n 6000)
  (define chain (line n))
  (define alternating
    (for/list ([i (in-range n)])
      (modulo i 2)))
  (collect-garbage)
  (define base (current-memory-use))
  (let ([fitted (adaboost-classifier-fit chain alternating #:max-depth #f #:n-estimators 2)])
    (check-equal? (adaboost-classifier-predict fitted chain) alternating)
    (collect-garbage)
    (check-pred (at-least (* 11999 200)) (- (current-memory-use) base)))
  (check-within (settled-delta base) 0 1000000))

(define four (line 4))

(test-case "what mlpack cannot fit or predict is refused"
  (define tree (decision-tree-classifier-fit four '(a b a b)))
  (define one-column (adaboost-classifier-fit four '(a b a b)))
  (check-refusals
   ["adaboost-classifier-fit: X: expected a host-matrix, got 5" (adaboost-classifier-fit 5 '(a b))]
   ["adaboost-classifier-fit: X: expected finite values, got +nan.0 at row 1, column 0"
    (adaboost-classifier-fit (column 0 +nan.0) '(a b))]
   [(string-append "adaboost-classifier-fit: y: expected an int64 host-vector, or a list of exact "
                   "integers, strings or symbols, got '(1.0 2.0 2.0 1.0)")
    (adaboost-classifier-fit four '(1.0 2.0 2.0 1.0))]
   ["adaboost-classifier-fit: y: expected 4 elements, got 3" (adaboost-classifier-fit four '(a b a))]
   ["adaboost-classifier-fit: y: expected at most 2 classes, got 3"
    (adaboost-classifier-fit four '(a b c a))]
   ["adaboost-classifier-fit: n-estimators: expected an exact integer of at least 1, got 0"
    (adaboost-classifier-fit four '(a b a b) #:n-estimators 0)]
   ["adaboost-classifier-fit: criterion: expected one of entropy, gini, got 'log-loss"
    (adaboost-classifier-fit four '(a b a b) #:criterion 'log-loss)]
   ["adaboost-classifier-fit: max-depth: expected #f or an exact integer of at least 1, got 0"
    (adaboost-classifier-fit four '(a b a b) #:max-depth 0)]
   [(string-append "adaboost-classifier-fit: min-samples-leaf: expected an exact integer of at "
                   "least 1, or a real of more than 0 and less than 1, got 0")
    (adaboost-classifier-fit four '(a b a b) #:min-samples-leaf 0)]
   ["adaboost-classifier-fit: random-state: expected an exact integer of at least 0, got -1"
    (adaboost-classifier-fit four '(a b a b) #:random-state -1)]
   ["adaboost-classifier-fit: no tree is better than chance"
    (adaboost-classifier-fit (list*->host-matrix '((0 0) (0 1) (1 0) (1 1))) '(0 1 1 0))]
   [(string-append "adaboost-classifier-result-estimator-weights: result: expected an "
                   "adaboost-classifier-result, got 5")
    (adaboost-classifier-result-estimator-weights 5)]
   [(string-append "adaboost-classifier-predict: result: expected an adaboost-classifier-result, "
                   "got #<decision-tree-classifier-result>")
    (adaboost-classifier-predict tree four)]
   ["adaboost-classifier-predict-proba: X: expected 1 columns, got 2"
    (adaboost-classifier-predict-proba one-column (list*->host-matrix '((0 1))))]
   ["adaboost-classifier-predict: X: expected finite values, got +inf.0 at row 0, column 0"
    (adaboost-classifier-predict one-column (column +inf.0))]))

(test-case "a later tree no better than chance leaves the fit standing"
  (define fitted
    (adaboost-classifier-fit (column 0 0 0 0 1 1 1 1) '(0 0 0 1 1 1 1 0) #:n-estimators 5))
  (define weights (weights-of fitted))
  (check-equal? (length weights) 5)
  (match-define (cons better later) weights)
  (check-close (list better) (list (log 3.0)) 1e-15)
  (for ([w (in-list later)])
    (check-within w 0.0 1e-12))
  (check-equal? (adaboost-classifier-predict fitted (column 0 1)) '(0 1))
  (check-close (probabilities fitted (column 0 1))
               (list (list unanimous (- 1.0 unanimous)) (list (- 1.0 unanimous) unanimous))
               1e-12))

(test-case "a long fit stays finite"
  (define fitted (adaboost-classifier-fit small diagonal #:max-depth 2 #:n-estimators 2000))
  (define weights (weights-of fitted))
  (for ([w (in-list weights)])
    (check-pred finite? w))
  (check-pred (lambda (n) (<= n 2000)) (length weights))
  (for ([row (in-list (probabilities fitted queries))])
    (check-within (apply + row) 1.0 1e-12)))
