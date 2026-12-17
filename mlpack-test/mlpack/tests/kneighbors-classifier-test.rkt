#lang racket/base

(require mlpack/core
         mlpack/neighbors
         (only-in racket/list remove-duplicates)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define line (list*->host-matrix '((0) (1) (3) (7))))

(define (predictions y query #:n-neighbors [k 1] #:weights [weights 'uniform])
  (kneighbors-classifier-predict (kneighbors-classifier-fit line y #:n-neighbors k #:weights weights)
                                 (and query (list*->host-matrix query))))

(define (shares y query #:n-neighbors [k 1] #:weights [weights 'uniform])
  (host-matrix->list* (kneighbors-classifier-predict-proba
                       (kneighbors-classifier-fit line y #:n-neighbors k #:weights weights)
                       (and query (list*->host-matrix query)))))

(test-case "predictions are labels of the kind that was fitted"
  (check-equal? (predictions '(b a b c) '((0.2) (6))) '(b c))
  (check-equal? (predictions '("b" "a" "b" "c") '((0.9) (6))) '("a" "c"))
  (check-equal? (predictions (list (expt 10 30) -1 0 0) '((0.2) (0.9))) (list (expt 10 30) -1))
  (define found (predictions (list->host-vector '(5 -2 5 9)) '((0.9) (2.5))))
  (check-equal? (host-vector-dtype found) 'int64)
  (check-equal? (host-vector->list found) '(-2 5)))

(test-case "the classes are in order, and each has a column"
  (define fitted (kneighbors-classifier-fit line '(z y z a) #:n-neighbors 3))
  (check-equal? (kneighbors-classifier-result-classes fitted) '(a y z))
  (check-equal? (kneighbors-classifier-result-n-samples-fit fitted) 4)
  (check-equal? (kneighbors-classifier-result-n-features-in fitted) 1)
  (check-close (host-matrix->list* (kneighbors-classifier-predict-proba fitted line))
               '((0 1/3 2/3) (0 1/3 2/3) (0 1/3 2/3) (1/3 1/3 1/3))))

(test-case "changing a string changes neither a model nor its predictions"
  (define label (string #\a))
  (define fitted (kneighbors-classifier-fit line (list label label "b" (string #\b)) #:n-neighbors 1))
  (string-set! label 0 #\z)
  (check-equal? (kneighbors-classifier-result-classes fitted) '("a" "b"))
  (define found (kneighbors-classifier-predict fitted line))
  (check-equal? found '("a" "a" "b" "b"))
  (check-true (andmap immutable? found)))

(test-case "the first class wins a tie"
  (check-equal? (predictions '(b b a a) '((0) (7)) #:n-neighbors 4) '(a a)))

(test-case "nearer rows can have more of a vote"
  (check-close (shares '(a b b b) '((0.5) (2.5)) #:n-neighbors 3 #:weights 'distance)
               (list (list 5/11 6/11) (list 3/23 20/23)))
  (check-equal? (predictions '(a b b b) '((0.25)) #:n-neighbors 3) '(b))
  (check-equal? (predictions '(a b b b) '((0.25)) #:n-neighbors 3 #:weights 'distance) '(a)))

(test-case "rows at no distance have all of the vote"
  (check-equal? (shares '(a b b b) '((0)) #:n-neighbors 4 #:weights 'distance) '((1.0 0.0)))
  (define twice (list*->host-matrix '((2) (2) (2) (3))))
  (check-close (host-matrix->list*
                (kneighbors-classifier-predict-proba
                 (kneighbors-classifier-fit twice '(a b b c) #:n-neighbors 4 #:weights 'distance)
                 (list*->host-matrix '((2)))))
               '((1/3 2/3 0))))

(test-case "distances of any size have votes"
  (for ([unit (in-list '(1e-300 1e150))])
    (define X (list*->host-matrix `((0) (,unit))))
    (define fitted (kneighbors-classifier-fit X '(a b) #:n-neighbors 2 #:weights 'distance))
    (check-close (host-matrix->list*
                  (kneighbors-classifier-predict-proba fitted (list*->host-matrix `((,(/ unit 4))))))
                 '((3/4 1/4)))))

(test-case "without a matrix, each fitted row is predicted from the others"
  (check-equal? (predictions '(a b c d) #f) '(b a b c)))

(test-case "the shares are those of the neighbours' labels"
  (define X (noise 600 3))
  (define labels
    (for/list ([i (in-range 600)])
      (modulo (* i i) 7)))
  (define names (list->vector labels))
  (for* ([metric (in-list '(euclidean manhattan chebyshev cosine))]
         [queries (in-list (list #f (noise 50 3 #:seed 2)))])
    (define-values (_ indices)
      (nearest-neighbors-kneighbors (nearest-neighbors-fit X #:metric metric) queries))
    (define fitted (kneighbors-classifier-fit X labels #:metric metric))
    (define classes (kneighbors-classifier-result-classes fitted))
    (check-equal? classes (sort (remove-duplicates labels) <))
    (check-close (host-matrix->list* (kneighbors-classifier-predict-proba fitted queries))
                 (for/list ([row (in-list (host-matrix->list* indices))])
                   (for/list ([class (in-list classes)])
                     (/ (for/sum ([i (in-list row)]) (if (equal? (vector-ref names i) class) 1 0))
                        5))))))

(test-case "a model answers side by side predictions on any number of threads"
  (define fitted
    (kneighbors-classifier-fit (noise 3000 3)
                               (for/list ([i (in-range 3000)])
                                 (modulo i 5))
                               #:weights 'distance))
  (check-threads-agree
   (lambda ()
     (host-matrix->list* (kneighbors-classifier-predict-proba fitted (noise 1000 3 #:seed 2)))))
  (check-threads-agree (lambda () (kneighbors-classifier-predict fitted))))

(test-case "a parameter set stands for its keywords"
  (define params
    (kneighbors-classifier-params #:n-neighbors 2 #:weights 'distance #:metric 'manhattan))
  (define-values (by-set by-keywords)
    (values (kneighbors-classifier-fit line '(a b b a) #:params params)
            (kneighbors-classifier-fit line
                                       '(a b b a)
                                       #:n-neighbors 2
                                       #:weights 'distance
                                       #:metric 'manhattan)))
  (match-define (list ours theirs)
    (for/list ([fitted (in-list (list by-set by-keywords))])
      (host-matrix->list* (kneighbors-classifier-predict-proba fitted))))
  (check-equal? ours theirs))

(test-case "refusals name their argument"
  (define fitted (kneighbors-classifier-fit line '(a b b a) #:n-neighbors 4))
  (define (not-labels who y)
    (format
     "~a: y: expected an int64 host-vector, or a list of exact integers, strings or symbols, got ~e"
     who
     y))
  (define floats (list->host-vector '(1.0 2.0 2.0 1.0)))
  (check-refusals
   ["kneighbors-classifier-fit: X: expected a host-matrix, got 5" (kneighbors-classifier-fit 5 '(a))]
   [(not-labels 'kneighbors-classifier-fit floats) (kneighbors-classifier-fit line floats)]
   [(not-labels 'kneighbors-classifier-fit '(a "b" a a))
    (kneighbors-classifier-fit line '(a "b" a a))]
   [(not-labels 'kneighbors-classifier-fit '()) (kneighbors-classifier-fit line '())]
   [(not-labels 'kneighbors-classifier-fit 'a) (kneighbors-classifier-fit line 'a)]
   ["kneighbors-classifier-fit: y: expected 4 elements, got 3"
    (kneighbors-classifier-fit line '(a b a))]
   ["kneighbors-classifier-fit: n-neighbors: expected at most 4, the fitted rows, got 5"
    (kneighbors-classifier-fit line '(a b b a))]
   ["kneighbors-classifier-fit: n-neighbors: expected an exact integer of at least 1, got 0"
    (kneighbors-classifier-fit line '(a b b a) #:n-neighbors 0)]
   ["kneighbors-classifier-fit: weights: expected one of distance, uniform, got 'inverse"
    (kneighbors-classifier-fit line '(a b b a) #:n-neighbors 1 #:weights 'inverse)]
   ["kneighbors-classifier-fit: metric: expected one of chebyshev, cosine, euclidean, manhattan, got 'l2"
    (kneighbors-classifier-fit line '(a b b a) #:n-neighbors 1 #:metric 'l2)]
   ["kneighbors-classifier-result-classes: result: expected a kneighbors-classifier-result, got 5"
    (kneighbors-classifier-result-classes 5)]
   ["kneighbors-classifier-predict: result: expected a kneighbors-classifier-result, got 5"
    (kneighbors-classifier-predict 5 line)]
   ["kneighbors-classifier-predict: X: expected 1 columns, got 2"
    (kneighbors-classifier-predict fitted (list*->host-matrix '((1 2))))]
   ["kneighbors-classifier-predict-proba: X: expected a host-matrix, got '(1)"
    (kneighbors-classifier-predict-proba fitted '(1))]
   ["kneighbors-classifier-predict: n-neighbors: expected at most 3, the other fitted rows, got 4"
    (kneighbors-classifier-predict fitted)]))
