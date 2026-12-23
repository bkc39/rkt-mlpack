#lang racket/base

(require mlpack
         (only-in racket/flonum for/flvector)
         (only-in racket/list append* make-list range take)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt"
                  allocated
                  check-all-refusals
                  check-refusals
                  check-threads-agree
                  noise
                  resident-memory
                  settled-memory-use)
         (only-in "private/model-bytes.rkt" mlpack-u16s reseal sealed)
         (only-in "private/twin.rkt" check-close))

(define X (noise 300 3 #:seed 6))
(define queries (noise 40 3 #:seed 7))
(define metrics '(euclidean manhattan chebyshev cosine))

(define invalid "bytes->model: the model is not valid: ")

(define (reloaded m)
  (bytes->model (model->bytes m)))

(define (vectors->lists found)
  (map host-vector->list (vector->list found)))

(define (ranked->lists search m Q k)
  (define-values (distances indices) (search m Q #:n-neighbors k))
  (list (host-matrix->list* distances) (host-matrix->list* indices)))

(define (answers m)
  (append (list (nearest-neighbors-result-n-samples-fit m) (nearest-neighbors-result-n-features-in m))
          (append* (for/list ([Q (in-list (list queries #f))])
                     (define-values (distances indices) (nearest-neighbors-radius-neighbors m Q))
                     (list (ranked->lists nearest-neighbors-kneighbors m Q #f)
                           (ranked->lists nearest-neighbors-kfurthest m Q 3)
                           (vectors->lists distances)
                           (vectors->lists indices))))))

(define (check-reloaded observe fitted [message ""])
  (define once (reloaded fitted))
  (check-equal? (observe once) (observe fitted) message)
  (check-equal? (observe (reloaded once)) (observe fitted) message))

(test-case "a loaded nearest neighbours model answers every query as the fitted one, for each metric, loaded once or twice"
  (for ([metric (in-list metrics)])
    (define radius (if (eq? metric 'cosine) 0.02 0.3))
    (check-reloaded answers
                    (nearest-neighbors-fit X #:n-neighbors 4 #:radius radius #:metric metric)
                    (symbol->string metric))))

(test-case "cosine rows whose stored lengths round away from 1 load and answer as fitted, once and twice"
  (define rows
    '((5e-324 5e-324 0.0) (5e-324 1e-323 0.0)
                          (1.5e-323 5e-324 5e-324)
                          (2e-323 1.5e-323 5e-324)
                          (1e307 1e307 1e307)
                          (1.0 2.0 -3.0)))
  (check-reloaded answers
                  (nearest-neighbors-fit (list*->host-matrix rows)
                                         #:n-neighbors 3
                                         #:radius 0.5
                                         #:metric 'cosine)))

(define rows (host-matrix-rows X))
(define label-kinds
  (list (for/list ([i (in-range rows)])
          (vector-ref #(dry wet damp) (modulo i 3)))
        (for/list ([i (in-range rows)])
          (if (even? (quotient i 7)) "even" "odd"))
        (for/list ([i (in-range rows)])
          (- (modulo (* i i) 5) 2))
        (list->host-vector (for/list ([i (in-range rows)])
                             (modulo i 4))
                           #:dtype 'int64)))

(define (as-data v)
  (cond
    [(host-matrix? v) (host-matrix->list* v)]
    [(host-vector? v) (host-vector->list v)]
    [else v]))

(define (classifier-answers m)
  (list (as-data (kneighbors-classifier-predict m queries))
        (host-matrix->list* (kneighbors-classifier-predict-proba m queries))
        (host-matrix->list* (kneighbors-classifier-predict-proba m))
        (kneighbors-classifier-result-classes m)
        (kneighbors-classifier-result-n-samples-fit m)
        (kneighbors-classifier-result-n-features-in m)))

(define (regressor-answers m)
  (list (as-data (kneighbors-regressor-predict m queries))
        (as-data (kneighbors-regressor-predict m))
        (kneighbors-regressor-result-n-samples-fit m)
        (kneighbors-regressor-result-n-features-in m)))

(define targets
  (list (list->host-vector (for/list ([row (in-list (host-matrix->list* X))])
                             (apply + row)))
        (list*->host-matrix (for/list ([row (in-list (host-matrix->list* X))])
                              (list (apply * row) (apply max row) -1.5)))))

(test-case "loaded classifiers and regressors predict as fitted, across labels, targets and weights"
  (for* ([weights (in-list '(uniform distance))]
         [metric (in-list '(euclidean cosine))])
    (for ([y (in-list label-kinds)])
      (check-reloaded classifier-answers
                      (kneighbors-classifier-fit X y #:n-neighbors 5 #:weights weights #:metric metric)))
    (for ([y (in-list targets)])
      (check-reloaded regressor-answers
                      (kneighbors-regressor-fit X y #:n-neighbors 4 #:weights weights #:metric metric)))))

(test-case "a loaded neighbours model saves to the bytes it was loaded from"
  (for ([metric (in-list metrics)])
    (for ([fitted (in-list (list (nearest-neighbors-fit X #:metric metric)
                                 (kneighbors-classifier-fit X (car label-kinds) #:metric metric)
                                 (kneighbors-regressor-fit X (cadr targets) #:metric metric)))])
      (define b (model->bytes fitted))
      (check-equal? (model->bytes (bytes->model b)) b (symbol->string metric)))))

(define big (model->bytes (nearest-neighbors-fit (noise 20000 8 #:seed 8))))

(test-case "the collector's count settles after 20 loads of 20,000 by 8 rows, and holds a loaded model's"
  (bytes->model big)
  (define base (settled-memory-use))
  (for ([_ (in-range 20)])
    (bytes->model big))
  (check-within (- (settled-memory-use) base) 0 1000000)
  (let ([held (bytes->model big)])
    (check >= (- (settled-memory-use) base) (* 8 20000 8))
    (check-equal? (nearest-neighbors-result-n-samples-fit held) 20000))
  (check-within (- (settled-memory-use) base) 0 1000000))

(test-case "on Linux, resident memory grows under 48 MB over 100 loads of 20,000 by 8 rows and 100 refused"
  (define forged (bytes-copy big))
  (bytes-copy! forged (- (bytes-length forged) 32) (integer->integer-bytes 7 8 #f #f))
  (define refused (reseal forged))
  (define (load-and-refuse n)
    (for ([_ (in-range n)])
      (bytes->model big)
      (check-refusals
       [(string-append invalid
                       "nearest-neighbors-result: n-samples-fit: expected the tree's 20000 rows, got 7")
        (bytes->model refused)])))
  (when (resident-memory)
    (load-and-refuse 10)
    (settled-memory-use)
    (define base (resident-memory))
    (load-and-refuse 100)
    (settled-memory-use)
    (check < (- (resident-memory) base) (* 48 1024 1024))))

(test-case "a model of 300,000 rows, over 2 MiB, saves and loads with every 997th row at its own index"
  (define n 300000)
  (define m
    (reloaded (nearest-neighbors-fit
               (flvector->host-matrix (for/flvector #:length n ([i (in-range n)]) (exact->inexact (* 3 i))) n 1))))
  (define sample (range 0 n 997))
  (define-values (distances indices)
    (nearest-neighbors-kneighbors m
                                  (list*->host-matrix (for/list ([i (in-list sample)])
                                                        (list (* 3 i))))
                                  #:n-neighbors 1))
  (check-equal? (host-matrix->list* indices) (map list sample))
  (check-equal? (host-matrix->list* distances) (make-list (length sample) '(0.0))))

(test-case "threads agree on a loaded model"
  (define many (noise 3000 4 #:seed 9))
  (define asked (noise 500 4 #:seed 10))
  (define nearest (reloaded (nearest-neighbors-fit many #:n-neighbors 5)))
  (define classifier
    (reloaded (kneighbors-classifier-fit many
                                         (for/list ([i (in-range 3000)])
                                           (modulo i 3))
                                         #:weights 'distance)))
  (check-threads-agree (lambda ()
                         (list (ranked->lists nearest-neighbors-kneighbors nearest asked #f)
                               (host-matrix->list* (kneighbors-classifier-predict-proba classifier
                                                                                        asked))))))

(define (tree-items #:metric [metric "euclidean"]
                    #:rows [n 3]
                    #:cols [cols 1]
                    #:values [values '(0.0 1.0 2.0)])
  `((str ,metric) (f64-matrix ,n ,cols ,@values)))

(define (nearest-items #:tree [tree (tree-items)]
                       #:n-samples-fit [n 3]
                       #:n-features-in [cols 1]
                       #:n-neighbors [k 1]
                       #:radius [radius 1.0])
  `((str "nearest-neighbors-result") ,mlpack-u16s
                                     ,@tree
                                     (count ,n)
                                     (count ,cols)
                                     (count ,k)
                                     (f64 ,radius)))

(define (terms-items terms)
  (cons `(count ,(length terms))
        (append* (for/list ([row (in-list terms)])
                   (cons `(count ,(length row))
                         (append* (for/list ([term (in-list row)])
                                    `((count ,(car term)) (f64 ,(cdr term))))))))))

(define (averages-items #:tree [tree (tree-items)]
                        #:terms [terms '(((0 . 1.0)) ((1 . 1.0)) ((1 . 1.0)))]
                        #:width [width 2]
                        #:n-neighbors [k 1]
                        #:weights [weights "uniform"])
  `(,@tree ,@(terms-items terms) (count ,width) (count ,k) (str ,weights)))

(define two-classes '((u8 2) (u8 0) (count 2) (str "a") (str "b")))

(define (classifier-items #:votes [votes (averages-items)]
                          #:labels [labels two-classes]
                          #:n-samples-fit [n 3]
                          #:n-features-in [cols 1])
  `((str "kneighbors-classifier-result") ,mlpack-u16s ,@votes ,@labels (count ,n) (count ,cols)))

(define (regressor-items #:averages [averages
                                     (averages-items #:terms '(((0 . 1.0)) ((0 . 2.0)) ((0 . 4.0)))
                                                     #:width 1)]
                         #:vector? [vector? #t]
                         #:n-samples-fit [n 3]
                         #:n-features-in [cols 1])
  `((str "kneighbors-regressor-result") ,mlpack-u16s
                                        ,@averages
                                        (u8 ,(if vector? 1 0))
                                        (count ,n)
                                        (count ,cols)))

(define int64-max (sub1 (expt 2 63)))

(test-case "neighbours models made by hand load, answer and save back to their bytes"
  (define three (list*->host-matrix '((0) (1) (2))))
  (define nearest (sealed (nearest-items)))
  (define-values (distances indices) (nearest-neighbors-kneighbors (bytes->model nearest) three))
  (check-equal? (host-matrix->list* indices) '((0) (1) (2)))
  (check-equal? (host-matrix->list* distances) '((0.0) (0.0) (0.0)))
  (define classifier (sealed (classifier-items)))
  (check-equal? (kneighbors-classifier-predict (bytes->model classifier) three) '(a b b))
  (define regressor (sealed (regressor-items)))
  (check-equal? (host-vector->list (kneighbors-regressor-predict (bytes->model regressor) three))
                '(1.0 2.0 4.0))
  (for ([b (in-list (list nearest classifier regressor))])
    (check-equal? (model->bytes (bytes->model b)) b)))

(define (tree-problems kind items)
  (for/list ([problem
              (in-list
               `(("metric: expected one of chebyshev, cosine, euclidean, manhattan, got 'minkowski"
                  ,(tree-items #:metric "minkowski"))
                 ("rows: expected at least 1 row and 1 column, got 0 by 1" ,(tree-items #:rows 0
                                                                                        #:values '()))
                 ("rows: expected at least 1 row and 1 column, got 3 by 0" ,(tree-items #:cols 0
                                                                                        #:values '()))
                 ("rows: expected finite values, got +nan.0 at row 1, column 0"
                  ,(tree-items #:values '(0.0 +nan.0 2.0)))
                 ("rows: expected finite values, got -inf.0 at row 2, column 0"
                  ,(tree-items #:values '(0.0 1.0 -inf.0)))
                 ("rows: the values are too large for their distances"
                  ,(tree-items #:values '(0.0 1e300 2.0)))))])
    (match-define (list message tree) problem)
    (list (string-append kind message) (items tree))))

(define forged-problems
  (append
   (tree-problems "nearest-neighbors-result: tree: " (lambda (tree) (nearest-items #:tree tree)))
   (tree-problems "kneighbors-classifier-result: votes: tree: "
                  (lambda (tree) (classifier-items #:votes (averages-items #:tree tree))))
   `(("nearest-neighbors-result: n-samples-fit: expected the tree's 3 rows, got 4"
      ,(nearest-items #:n-samples-fit 4))
     (,(format "nearest-neighbors-result: n-samples-fit: expected the tree's 3 rows, got ~a"
               int64-max)
      ,(nearest-items #:n-samples-fit int64-max))
     ("nearest-neighbors-result: n-features-in: expected the tree's 1 columns, got 2"
      ,(nearest-items #:n-features-in 2))
     ("nearest-neighbors-result: n-neighbors: expected an exact integer of at least 1, got 0"
      ,(nearest-items #:n-neighbors 0))
     ("nearest-neighbors-result: radius: expected a finite real of at least 0, got -1.0"
      ,(nearest-items #:radius -1.0))
     ("nearest-neighbors-result: radius: expected a finite real of at least 0, got +nan.0"
      ,(nearest-items #:radius +nan.0))
     ("nearest-neighbors-result: radius: expected a finite real of at least 0, got +inf.0"
      ,(nearest-items #:radius +inf.0))
     ("kneighbors-classifier-result: votes: terms: expected 3 rows of terms, got 2"
      ,(classifier-items #:votes (averages-items #:terms '(((0 . 1.0)) ((1 . 1.0))))))
     ("kneighbors-classifier-result: votes: width: expected at least 1, got 0"
      ,(classifier-items #:votes (averages-items #:width 0)))
     ("kneighbors-classifier-result: votes: terms: expected columns below 2, got 2 at row 1"
      ,(classifier-items #:votes (averages-items #:terms '(((0 . 1.0)) ((2 . 1.0)) ((5 . 1.0))))))
     ("kneighbors-classifier-result: votes: n-neighbors: expected an exact integer from 1 to 3, got 0"
      ,(classifier-items #:votes (averages-items #:n-neighbors 0)))
     ("kneighbors-classifier-result: votes: n-neighbors: expected an exact integer from 1 to 3, got 4"
      ,(classifier-items #:votes (averages-items #:n-neighbors 4)))
     ("kneighbors-classifier-result: votes: weights: expected one of distance, uniform, got 'median"
      ,(classifier-items #:votes (averages-items #:weights "median")))
     ("kneighbors-classifier-result: n-samples-fit: expected the tree's 3 rows, got 2"
      ,(classifier-items #:n-samples-fit 2))
     ("kneighbors-classifier-result: n-features-in: expected the tree's 1 columns, got 0"
      ,(classifier-items #:n-features-in 0))
     ("kneighbors-classifier-result: votes: expected 2 columns, one for each class, got 3"
      ,(classifier-items #:votes (averages-items #:width 3)))
     ("kneighbors-classifier-result: votes: row 1 does not vote once for one class"
      ,(classifier-items #:votes (averages-items #:terms '(((0 . 1.0)) ((1 . 0.5)) ((1 . 1.0))))))
     ("kneighbors-classifier-result: votes: row 0 does not vote once for one class"
      ,(classifier-items #:votes (averages-items #:terms '(((0 . 1.0) (1 . 1.0)) ((1 . 1.0))
                                                                                 ((1 . 1.0))))))
     ("kneighbors-classifier-result: votes: row 2 does not vote once for one class"
      ,(classifier-items #:votes (averages-items #:terms '(((0 . 1.0)) ((1 . 1.0)) ()))))
     ("kneighbors-classifier-result: votes: no row votes for column 1"
      ,(classifier-items #:votes (averages-items #:terms '(((0 . 1.0)) ((0 . 1.0)) ((0 . 1.0))))))
     ("kneighbors-regressor-result: n-samples-fit: expected the tree's 3 rows, got 1"
      ,(regressor-items #:n-samples-fit 1))
     ("kneighbors-regressor-result: n-features-in: expected the tree's 1 columns, got 3"
      ,(regressor-items #:n-features-in 3))
     ("kneighbors-regressor-result: averages: expected 1 column for vector targets, got 2"
      ,(regressor-items #:averages
                        (averages-items #:terms '(((0 . 1.0) (1 . 1.0)) ((0 . 2.0) (1 . 1.0))
                                                                        ((0 . 4.0) (1 . 1.0))))))
     ("kneighbors-regressor-result: averages: row 2 does not hold the 2 targets"
      ,(regressor-items #:vector? #f
                        #:averages
                        (averages-items #:terms '(((0 . 1.0) (1 . 1.0)) ((0 . 2.0) (1 . 1.0))
                                                                        ((1 . 4.0) (0 . 1.0))))))
     ("kneighbors-regressor-result: averages: row 1 does not hold the 2 targets"
      ,(regressor-items #:vector? #f
                        #:averages
                        (averages-items #:terms '(((0 . 1.0) (1 . 1.0)) ((0 . 2.0))
                                                                        ((0 . 4.0) (1 . 1.0))))))
     ("kneighbors-regressor-result: averages: expected finite values, got +nan.0 at row 1, column 0"
      ,(regressor-items #:averages (averages-items #:terms '(((0 . 1.0)) ((0 . +nan.0)) ((0 . 4.0)))
                                                   #:width 1)))
     ("kneighbors-regressor-result: averages: expected finite values, got -inf.0 at row 2, column 1"
      ,(regressor-items #:vector? #f
                        #:averages (averages-items #:terms '(((0 . 1.0) (1 . 1.0))
                                                             ((0 . 2.0) (1 . 1.0))
                                                             ((0 . 4.0) (1 . -inf.0)))))))))

(test-case "each forged problem of a neighbours model is refused with its message"
  (check-all-refusals (for/list ([problem (in-list forged-problems)])
                        (match-define (list message items) problem)
                        (cons (string-append invalid message)
                              (lambda () (bytes->model (sealed items)))))))

(test-case "a loaded n-neighbors of 2^63 - 1 loads, and a search without k refuses with under 1 MB allocated"
  (define m (bytes->model (sealed (nearest-items #:n-neighbors int64-max))))
  (define three (list*->host-matrix '((0) (1) (2))))
  (check
   <
   (allocated
    (lambda ()
      (check-refusals
       [(format
         "nearest-neighbors-kneighbors: n-neighbors: expected at most 2, the other fitted rows, got ~a"
         int64-max)
        (nearest-neighbors-kneighbors m)]
       [(format
         "nearest-neighbors-kfurthest: n-neighbors: expected at most 3, the fitted rows, got ~a"
         int64-max)
        (nearest-neighbors-kfurthest m three)])))
   (* 1024 1024)))

(define wide (expt 2 60))

(test-case "a width of 2^60 with honest terms is refused on loading, under 1 MB allocated"
  (define cases
    `((,(format "kneighbors-classifier-result: votes: expected 2 columns, one for each class, got ~a"
                wide)
       ,(classifier-items #:votes (averages-items #:width wide)))
      (,(format "kneighbors-regressor-result: averages: expected 1 column for vector targets, got ~a"
                wide)
       ,(regressor-items #:averages (averages-items #:terms '(((0 . 1.0)) ((0 . 2.0)) ((0 . 4.0)))
                                                    #:width wide)))
      (,(format "kneighbors-regressor-result: averages: row 0 does not hold the ~a targets" wide)
       ,(regressor-items #:vector? #f
                         #:averages (averages-items #:terms '(((0 . 1.0)) ((0 . 2.0)) ((0 . 4.0)))
                                                    #:width wide)))))
  (for ([entry (in-list cases)])
    (match-define (list message items) entry)
    (define b (sealed items))
    (check <
           (allocated (lambda () (check-refusals [(string-append invalid message) (bytes->model b)])))
           (* 1024 1024))))

(test-case "counts no bytes stand behind end early, under 1 MB allocated"
  (define forged
    (list
     (sealed (nearest-items #:tree (tree-items #:rows (expt 2 40) #:values '())))
     (sealed `((str "kneighbors-classifier-result") ,mlpack-u16s ,@(tree-items) (count ,(expt 2 62))))
     (sealed `((str "kneighbors-classifier-result") ,mlpack-u16s
                                                    ,@(tree-items)
                                                    (count 3)
                                                    (count ,(expt 2 62))))))
  (for ([b (in-list forged)])
    (check <
           (allocated (lambda ()
                        (check-refusals [(string-append invalid "it ends early") (bytes->model b)])))
           (* 1024 1024))))

(define bars (make-string 400000 #\|))

(for ([case
       (in-list
        `(("metric"
           "nearest-neighbors-result: tree: metric: expected one of chebyshev, cosine, euclidean, manhattan, got a symbol of 400000 characters"
           ,(nearest-items #:tree (tree-items #:metric bars)))
          ("weights"
           "kneighbors-classifier-result: votes: weights: expected one of distance, uniform, got a symbol of 400000 characters"
           ,(classifier-items #:votes (averages-items #:weights bars)))))])
  (match-define (list field message items) case)
  (define b (sealed items))
  (test-case (format "a ~a of 400,000 bars is refused by its length" field)
    (check-refusals [(string-append invalid message) (bytes->model b)]))
  (test-case (format "a ~a of 400,000 bars costs at most 16 times the file's size to refuse" field)
    (check <
           (allocated (lambda () (check-exn exn:fail:mlpack? (lambda () (bytes->model b)))))
           (* 16 (bytes-length b)))))

(define (brute-cosine fitted q k)
  (define (unit v)
    (define norm (sqrt (apply + (map * v v))))
    (map (lambda (x) (/ x norm)) v))
  (define u (unit q))
  (define scored
    (for/list ([r (in-list fitted)]
               [i (in-naturals)])
      (cons (/ (apply + (map (lambda (a b) (* (- a b) (- a b))) u r)) 2) i)))
  (take (sort scored < #:key car) k))

(test-case "hostile rows: refusals, and rows a fit makes or cannot make load and answer"
  (define (loaded-answers fitted Q k)
    (define m (reloaded fitted))
    (check-equal? (ranked->lists nearest-neighbors-kneighbors m Q k)
                  (ranked->lists nearest-neighbors-kneighbors fitted Q k)))
  (define duplicates (list*->host-matrix (append (make-list 50 '(1 2)) (make-list 30 '(3 -1)))))
  (loaded-answers (nearest-neighbors-fit duplicates) (list*->host-matrix '((0 0) (3 -1) (2 2))) 40)
  (loaded-answers (nearest-neighbors-fit (list*->host-matrix '((4 5))))
                  (list*->host-matrix '((0 0)))
                  1)
  (define chain
    (list*->host-matrix (for/list ([i (in-range 1000)])
                          (list (expt 2.0 (- i 1070))))))
  (loaded-answers (nearest-neighbors-fit chain) (list*->host-matrix '((0.0) (1e-300) (1.0))) 3)
  (define small (reloaded (nearest-neighbors-fit (list*->host-matrix '((0) (1) (2))))))
  (check-refusals
   ["nearest-neighbors-kneighbors: n-neighbors: expected at most 3, the fitted rows, got 5"
    (nearest-neighbors-kneighbors small (list*->host-matrix '((0))) #:n-neighbors 5)])
  (define zero-row '((1.0 0.0) (0.0 0.0) (0.0 1.0) (0.6 0.8)))
  (define cosine
    (bytes->model
     (sealed (nearest-items
              #:tree (tree-items #:metric "cosine" #:rows 4 #:cols 2 #:values (append* zero-row))
              #:n-samples-fit 4
              #:n-features-in 2))))
  (for ([q (in-list '((3.0 0.0) (0.0 -2.0) (1.0 2.0)))])
    (match-define (list distances indices)
      (ranked->lists nearest-neighbors-kneighbors cosine (list*->host-matrix (list q)) 4))
    (define want (brute-cosine zero-row q 4))
    (check-equal? (car indices) (map cdr want) (format "~a" q))
    (check-close (car distances) (map car want) 1e-12)))

(test-case "a forged row that is not finite is refused for each kind"
  (define (refusal kind value)
    (format "~a~a: rows: expected finite values, got ~a at row 0, column 0" invalid kind value))
  (check-all-refusals
   (append*
    (for/list ([value (in-list '(+nan.0 +inf.0 -inf.0))])
      (define tree (tree-items #:values (list value 1.0 2.0)))
      (list (cons (refusal "nearest-neighbors-result: tree" value)
                  (lambda () (bytes->model (sealed (nearest-items #:tree tree)))))
            (cons (refusal "kneighbors-classifier-result: votes: tree" value)
                  (lambda ()
                    (bytes->model (sealed (classifier-items #:votes (averages-items #:tree tree))))))
            (cons (refusal "kneighbors-regressor-result: averages: tree" value)
                  (lambda ()
                    (bytes->model (sealed (regressor-items
                                           #:averages (averages-items
                                                       #:tree tree
                                                       #:terms '(((0 . 1.0)) ((0 . 2.0)) ((0 . 4.0)))
                                                       #:width 1)))))))))))

(test-case "a loaded radius of 1e308 finds every row, and a radius of 0 only equal rows"
  (define far (bytes->model (sealed (nearest-items #:radius 1e308))))
  (define-values (_distances indices) (nearest-neighbors-radius-neighbors far))
  (check-equal? (vectors->lists indices) '((1 2) (0 2) (1 0)))
  (define none (bytes->model (sealed (nearest-items #:radius 0.0))))
  (define-values (_none-distances found) (nearest-neighbors-radius-neighbors none))
  (check-equal? (vectors->lists found) '(() () ())))
