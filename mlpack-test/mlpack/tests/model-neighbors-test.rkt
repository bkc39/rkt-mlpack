#lang racket/base

(require mlpack
         (only-in racket/flonum for/flvector)
         (only-in racket/list append* append-map make-list range take)
         (only-in racket/match match match-define match-lambda)
         rackunit
         (only-in "private/laws.rkt"
                  allocated
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  check-threads-agree
                  noise
                  resident-memory
                  settled-memory-use)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s reseal sealed two-classes)
         (only-in "private/model-probes.rkt" ->data found->lists three-rows)
         (only-in "private/twin.rkt" check-close))

(define X (noise 300 3 #:seed 6))
(define queries (noise 40 3 #:seed 7))
(define metrics '(euclidean manhattan chebyshev cosine))

(define (reloaded m)
  (bytes->model (model->bytes m)))

(define (check-reloaded observe fitted [message ""])
  (define once (reloaded fitted))
  (check-equal? (observe once) (observe fitted) message)
  (check-equal? (observe (reloaded once)) (observe fitted) message))

(define (ranked->lists search m Q k)
  (define-values (distances indices) (search m Q #:n-neighbors k))
  (list (found->lists distances) (found->lists indices)))

(define (answers m)
  (append (list (nearest-neighbors-result-n-samples-fit m) (nearest-neighbors-result-n-features-in m))
          (append-map (lambda (Q)
                        (define-values (distances indices) (nearest-neighbors-radius-neighbors m Q))
                        (list (ranked->lists nearest-neighbors-kneighbors m Q #f)
                              (ranked->lists nearest-neighbors-kfurthest m Q 3)
                              (found->lists distances)
                              (found->lists indices)))
                      (list queries #f))))

(test-case "a loaded nearest neighbours model answers every query as the fitted one, for each metric, loaded once or twice"
  (for ([metric (in-list metrics)])
    (define radius (if (eq? metric 'cosine) 0.02 0.3))
    (check-reloaded answers
                    (nearest-neighbors-fit X #:n-neighbors 4 #:radius radius #:metric metric)
                    (symbol->string metric))))

(test-case "cosine rows whose stored lengths round away from 1 load and answer as fitted, once and twice"
  (define subnormal
    '((5e-324 5e-324 0.0) (5e-324 1e-323 0.0)
                          (1.5e-323 5e-324 5e-324)
                          (2e-323 1.5e-323 5e-324)
                          (1e307 1e307 1e307)
                          (1.0 2.0 -3.0)))
  (check-reloaded answers
                  (nearest-neighbors-fit (list*->host-matrix subnormal)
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

(define (classifier-answers m)
  (list (->data (kneighbors-classifier-predict m queries))
        (host-matrix->list* (kneighbors-classifier-predict-proba m queries))
        (host-matrix->list* (kneighbors-classifier-predict-proba m))
        (kneighbors-classifier-result-classes m)
        (kneighbors-classifier-result-n-samples-fit m)
        (kneighbors-classifier-result-n-features-in m)))

(define (regressor-answers m)
  (list (->data (kneighbors-regressor-predict m queries))
        (->data (kneighbors-regressor-predict m))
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
      (check-reloaded
       classifier-answers
       (kneighbors-classifier-fit X y #:n-neighbors 5 #:weights weights #:metric metric)))
    (for ([y (in-list targets)])
      (check-reloaded
       regressor-answers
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
  (define held (bytes->model big))
  (check >= (- (settled-memory-use) base) (* 8 20000 8))
  (check-equal? (nearest-neighbors-result-n-samples-fit held) 20000)
  (check-within (- (settled-memory-use) base) 0 1000000))

(test-case "on Linux, resident memory grows under 48 MB over 100 loads of 20,000 by 8 rows and 100 refused"
  (define seven (bytes-copy big))
  (bytes-copy! seven (- (bytes-length seven) 32) (integer->integer-bytes 7 8 #f #f))
  (define refused (reseal seven))
  (define (load-and-refuse n)
    (for ([_ (in-range n)])
      (bytes->model big)
      (check-refusals [(invalid "nearest-neighbors-result"
                                "n-samples-fit: expected the tree's 20000 rows, got 7")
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
    (reloaded (nearest-neighbors-fit (flvector->host-matrix (for/flvector #:length n
                                                                          ([i (in-range n)])
                                                                          (exact->inexact (* 3 i)))
                                                            n
                                                            1))))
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

(define kinds
  '((nearest "nearest-neighbors-result" "tree")
    (classifier "kneighbors-classifier-result" "votes: tree")
    (regressor "kneighbors-regressor-result" "averages: tree")))

(define (kind-name kind)
  (match (assq kind kinds)
    [(list _ name _) name]))

(define (setting overrides key default)
  (match (assq key overrides)
    [(list _ value) value]
    [#f default]))

(define (tree-items overrides)
  (define (given key default)
    (setting overrides key default))
  `((str ,(given 'metric "euclidean"))
    (f64-matrix ,(given 'rows 3) ,(given 'cols 1) ,@(given 'values '(0.0 1.0 2.0)))))

(define (terms-items terms)
  (cons `(count ,(length terms))
        (append-map (lambda (row)
                      (cons `(count ,(length row))
                            (append-map (match-lambda
                                          [(cons column value) `((count ,column) (f64 ,value))])
                                        row)))
                    terms)))

(define classifier-terms '(((0 . 1.0)) ((1 . 1.0)) ((1 . 1.0))))
(define regressor-terms '(((0 . 1.0)) ((0 . 2.0)) ((0 . 4.0))))

;; An honest model of three rows of one column, but for the overrides.
(define (forged kind [overrides '()])
  (define (given key default)
    (setting overrides key default))
  (define regressor? (eq? kind 'regressor))
  (define averages
    `(,@(tree-items overrides)
      ,@(terms-items (given 'terms (if regressor? regressor-terms classifier-terms)))
      (count ,(given 'width (if regressor? 1 2)))
      (count ,(given 'n-neighbors 1))
      (str ,(given 'weights "uniform"))))
  (define shape `((count ,(given 'n-samples-fit 3)) (count ,(given 'n-features-in 1))))
  (define fields
    (match kind
      ['nearest
       `(,@(tree-items overrides) ,@shape (count ,(given 'n-neighbors 1)) (f64 ,(given 'radius 1.0)))]
      ['classifier `(,@averages ,@two-classes ,@shape)]
      ['regressor `(,@averages (u8 ,(if (given 'vector? #t) 1 0)) ,@shape)]))
  `((str ,(kind-name kind)) ,mlpack-u16s ,@fields))

(define (check-forged-refusals cases)
  (check-all-refusals (for/list ([entry (in-list cases)])
                        (match-define (list kind overrides message) entry)
                        (cons (invalid (kind-name kind) message)
                              (lambda () (bytes->model (sealed (forged kind overrides))))))))

(test-case "neighbours models made by hand load, answer and save back to their bytes"
  (define nearest (sealed (forged 'nearest)))
  (define-values (distances indices) (nearest-neighbors-kneighbors (bytes->model nearest) three-rows))
  (check-equal? (host-matrix->list* indices) '((0) (1) (2)))
  (check-equal? (host-matrix->list* distances) '((0.0) (0.0) (0.0)))
  (define classifier (sealed (forged 'classifier)))
  (check-equal? (kneighbors-classifier-predict (bytes->model classifier) three-rows) '(a b b))
  (define regressor (sealed (forged 'regressor)))
  (check-equal? (host-vector->list (kneighbors-regressor-predict (bytes->model regressor) three-rows))
                '(1.0 2.0 4.0))
  (for ([b (in-list (list nearest classifier regressor))])
    (check-equal? (model->bytes (bytes->model b)) b)))

(define tree-problems
  '((((metric "minkowski"))
     "metric: expected one of chebyshev, cosine, euclidean, manhattan, got 'minkowski")
    (((rows 0) (values ())) "rows: expected at least 1 row and 1 column, got 0 by 1")
    (((cols 0) (values ())) "rows: expected at least 1 row and 1 column, got 3 by 0")
    (((values (0.0 +nan.0 2.0))) "rows: expected finite values, got +nan.0 at row 1, column 0")
    (((values (0.0 1.0 -inf.0))) "rows: expected finite values, got -inf.0 at row 2, column 0")
    (((values (+inf.0 1.0 2.0))) "rows: expected finite values, got +inf.0 at row 0, column 0")
    (((values (+nan.0 1.0 2.0))) "rows: expected finite values, got +nan.0 at row 0, column 0")
    (((values (-inf.0 1.0 2.0))) "rows: expected finite values, got -inf.0 at row 0, column 0")
    (((values (0.0 1e300 2.0))) "rows: the values are too large for their distances")))

(define int64-max (sub1 (expt 2 63)))

(define (two-targets . third)
  `(((0 . 1.0) (1 . 1.0)) ((0 . 2.0) (1 . 1.0)) ,third))

(define forged-problems
  `((nearest ((n-samples-fit 4)) "n-samples-fit: expected the tree's 3 rows, got 4")
    (nearest ((n-samples-fit ,int64-max))
             ,(format "n-samples-fit: expected the tree's 3 rows, got ~a" int64-max))
    (nearest ((n-features-in 2)) "n-features-in: expected the tree's 1 columns, got 2")
    (nearest ((n-neighbors 0)) "n-neighbors: expected an exact integer of at least 1, got 0")
    (nearest ((radius -1.0)) "radius: expected a finite real of at least 0, got -1.0")
    (nearest ((radius +nan.0)) "radius: expected a finite real of at least 0, got +nan.0")
    (nearest ((radius +inf.0)) "radius: expected a finite real of at least 0, got +inf.0")
    (classifier ((terms (((0 . 1.0)) ((1 . 1.0))))) "votes: terms: expected 3 rows of terms, got 2")
    (classifier ((width 0)) "votes: width: expected at least 1, got 0")
    (classifier ((terms (((0 . 1.0)) ((2 . 1.0)) ((5 . 1.0)))))
                "votes: terms: expected columns below 2, got 2 at row 1")
    (classifier ((n-neighbors 0)) "votes: n-neighbors: expected an exact integer from 1 to 3, got 0")
    (classifier ((n-neighbors 4)) "votes: n-neighbors: expected an exact integer from 1 to 3, got 4")
    (classifier ((weights "median")) "votes: weights: expected one of distance, uniform, got 'median")
    (classifier ((n-samples-fit 2)) "n-samples-fit: expected the tree's 3 rows, got 2")
    (classifier ((n-features-in 0)) "n-features-in: expected the tree's 1 columns, got 0")
    (classifier ((width 3)) "votes: expected 2 columns, one for each class, got 3")
    (classifier ((terms (((0 . 1.0)) ((1 . 0.5)) ((1 . 1.0)))))
                "votes: row 1 does not vote once for one class")
    (classifier ((terms (((0 . 1.0) (1 . 1.0)) ((1 . 1.0)) ((1 . 1.0)))))
                "votes: row 0 does not vote once for one class")
    (classifier ((terms (((0 . 1.0)) ((1 . 1.0)) ())))
                "votes: row 2 does not vote once for one class")
    (classifier ((terms (((0 . 1.0)) ((0 . 1.0)) ((0 . 1.0))))) "votes: no row votes for column 1")
    (regressor ((n-samples-fit 1)) "n-samples-fit: expected the tree's 3 rows, got 1")
    (regressor ((n-features-in 3)) "n-features-in: expected the tree's 1 columns, got 3")
    (regressor ((terms ,(two-targets '(0 . 4.0) '(1 . 1.0))) (width 2))
               "averages: expected 1 column for vector targets, got 2")
    (regressor ((terms ,(two-targets '(1 . 4.0) '(0 . 1.0))) (width 2) (vector? #f))
               "averages: row 2 does not hold the 2 targets")
    (regressor ((width 2) (vector? #f)
                          (terms (((0 . 1.0) (1 . 1.0)) ((0 . 2.0)) ((0 . 4.0) (1 . 1.0)))))
               "averages: row 1 does not hold the 2 targets")
    (regressor ((terms (((0 . 1.0)) ((0 . +nan.0)) ((0 . 4.0)))))
               "averages: expected finite values, got +nan.0 at row 1, column 0")
    (regressor ((terms ,(two-targets '(0 . 4.0) '(1 . -inf.0))) (width 2) (vector? #f))
               "averages: expected finite values, got -inf.0 at row 2, column 1")))

(test-case "each forged problem of a neighbours model is refused with its message"
  (check-forged-refusals (append (for*/list ([kind (in-list kinds)]
                                             [problem (in-list tree-problems)])
                                   (match-define (list tag _ where) kind)
                                   (match-define (list overrides message) problem)
                                   (list tag overrides (format "~a: ~a" where message)))
                                 forged-problems)))

(test-case "a loaded n-neighbors of 2^63 - 1 loads, and a search without k refuses with under 1 MB allocated"
  (define m (bytes->model (sealed (forged 'nearest `((n-neighbors ,int64-max))))))
  (check-cheap-refusals
   [(format
     "nearest-neighbors-kneighbors: n-neighbors: expected at most 2, the other fitted rows, got ~a"
     int64-max)
    (nearest-neighbors-kneighbors m)]
   [(format "nearest-neighbors-kfurthest: n-neighbors: expected at most 3, the fitted rows, got ~a"
            int64-max)
    (nearest-neighbors-kfurthest m three-rows)]))

(define wide (expt 2 60))

(test-case "a width of 2^60 with honest terms is refused on loading, under 1 MB allocated"
  (for ([entry (in-list
                `((classifier ((width ,wide))
                              ,(format "votes: expected 2 columns, one for each class, got ~a" wide))
                  (regressor ((width ,wide))
                             ,(format "averages: expected 1 column for vector targets, got ~a" wide))
                  (regressor ((width ,wide) (vector? #f))
                             ,(format "averages: row 0 does not hold the ~a targets" wide))))])
    (match-define (list kind overrides message) entry)
    (define b (sealed (forged kind overrides)))
    (check-cheap-refusals [(invalid (kind-name kind) message) (bytes->model b)])))

(test-case "counts no bytes stand behind end early, under 1 MB allocated"
  (define classifier `((str "kneighbors-classifier-result") ,mlpack-u16s ,@(tree-items '())))
  (for ([b (in-list (list (sealed (forged 'nearest `((rows ,(expt 2 40)) (values ()))))
                          (sealed `(,@classifier (count ,(expt 2 62))))
                          (sealed `(,@classifier (count 3) (count ,(expt 2 62))))))])
    (check-cheap-refusals [(invalid "it ends early") (bytes->model b)])))

(define bars (make-string 400000 #\|))

(for ([entry
       (in-list
        `((nearest
           metric
           "tree: metric: expected one of chebyshev, cosine, euclidean, manhattan, got a symbol of 400000 characters")
          (classifier
           weights
           "votes: weights: expected one of distance, uniform, got a symbol of 400000 characters")))])
  (match-define (list kind key message) entry)
  (define b (sealed (forged kind `((,key ,bars)))))
  (test-case (format "a ~a of 400,000 bars is refused by its length" key)
    (check-refusals [(invalid (kind-name kind) message) (bytes->model b)]))
  (for ([width (in-list '(256 1000000))])
    (test-case (format
                "a ~a of 400,000 bars costs at most 16 times the file's size to refuse, with errors printed to ~a characters"
                key
                width)
      (check <
             (allocated (lambda ()
                          (parameterize ([error-print-width width])
                            (check-exn exn:fail:mlpack? (lambda () (bytes->model b))))))
             (* 16 (bytes-length b))))))

(test-case "a metric with a control character is refused by its length"
  (check-refusals
   [(invalid
     "nearest-neighbors-result"
     "tree: metric: expected one of chebyshev, cosine, euclidean, manhattan, got a symbol of 8 characters")
    (bytes->model (sealed (forged 'nearest '((metric "\e[31mred")))))]))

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
  (define small (reloaded (nearest-neighbors-fit three-rows)))
  (check-refusals
   ["nearest-neighbors-kneighbors: n-neighbors: expected at most 3, the fitted rows, got 5"
    (nearest-neighbors-kneighbors small (list*->host-matrix '((0))) #:n-neighbors 5)])
  (define zero-row '((1.0 0.0) (0.0 0.0) (0.0 1.0) (0.6 0.8)))
  (define cosine
    (bytes->model (sealed (forged 'nearest
                                  `((metric "cosine") (rows 4)
                                                      (cols 2)
                                                      (values ,(append* zero-row))
                                                      (n-samples-fit 4)
                                                      (n-features-in 2))))))
  (for ([q (in-list '((3.0 0.0) (0.0 -2.0) (1.0 2.0)))])
    (match-define (list distances indices)
      (ranked->lists nearest-neighbors-kneighbors cosine (list*->host-matrix (list q)) 4))
    (define want (brute-cosine zero-row q 4))
    (check-equal? (car indices) (map cdr want) (format "~a" q))
    (check-close (car distances) (map car want) 1e-12)))

(test-case "a loaded radius of 1e308 finds every row, and a radius of 0 only equal rows"
  (define far (bytes->model (sealed (forged 'nearest '((radius 1e308))))))
  (define-values (_distances indices) (nearest-neighbors-radius-neighbors far))
  (check-equal? (found->lists indices) '((1 2) (0 2) (1 0)))
  (define none (bytes->model (sealed (forged 'nearest '((radius 0.0))))))
  (define-values (_none-distances found) (nearest-neighbors-radius-neighbors none))
  (check-equal? (found->lists found) '(() () ())))
