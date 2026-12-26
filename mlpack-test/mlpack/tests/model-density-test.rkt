#lang racket/base

(require mlpack
         (only-in (submod mlpack/density/private/kernel-density model)
                  [kernel-density-result assembled])
         (only-in racket/list make-list)
         (only-in racket/match match-define match-lambda)
         rackunit
         (only-in "private/laws.rkt"
                  allocated
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  check-resident-growth
                  check-threads-agree
                  huge
                  huge-shown
                  noise)
         (only-in "private/model-bytes.rkt"
                  int64-max
                  invalid
                  mlpack-u16s
                  rows-item
                  rows-problems
                  rows-settings
                  sealed
                  setting)
         (only-in "private/model-laws.rkt"
                  bars
                  check-collector-settles
                  check-reloaded
                  reloaded
                  test-refused-by-length)
         (only-in "private/model-probes.rkt" ->data three-rows))

(define X (noise 300 3 #:seed 11))
(define queries (noise 40 3 #:seed 12))
(define kernels '(gaussian tophat epanechnikov exponential linear))

(define (answers m)
  (list (->data (kernel-density-score-samples m queries))
        (kernel-density-score m queries)
        (kernel-density-result-bandwidth m)
        (kernel-density-result-n-samples-fit m)
        (kernel-density-result-n-features-in m)))

(test-case "a loaded kernel density scores as it did fitted"
  (for* ([kernel (in-list kernels)]
         [rtol (in-list '(0 0.05))]
         [bandwidth (in-list '(0.5 scott))])
    (check-reloaded answers
                    (kernel-density-fit X #:kernel kernel #:rtol rtol #:bandwidth bandwidth)
                    (format "~a ~a ~a" kernel rtol bandwidth))))

(test-case "a loaded kernel density saves to the bytes it was loaded from"
  (for ([kernel (in-list kernels)])
    (define b
      (model->bytes (kernel-density-fit X #:kernel kernel #:rtol 0.05 #:bandwidth 'silverman)))
    (check-equal? (model->bytes (bytes->model b)) b (symbol->string kernel))))

(define (forged [overrides '()])
  (define (given key default)
    (setting overrides key default))
  `((str "kernel-density-result") ,mlpack-u16s
                                  ,(rows-item overrides)
                                  (count ,(given 'n-samples-fit 3))
                                  (count ,(given 'n-features-in 1))
                                  (f64 ,(given 'bandwidth 1.0))
                                  (str ,(given 'kernel "gaussian"))
                                  (f64 ,(given 'rtol 0.0))))

(define big-rows (noise 20000 8 #:seed 13))

(define (big . overrides)
  (sealed (forged (append overrides (rows-settings big-rows)))))

(test-case "the collector's count settles after 20 loads of 20,000 by 8 rows, and holds a loaded model's"
  (check-collector-settles (big) (* 8 20000 8) kernel-density-result-n-samples-fit 20000))

(test-case "on Linux, resident memory grows under 48 MB over 100 loads of 20,000 by 8 rows and 100 refused"
  (define honest (big))
  (define refused (big '(n-samples-fit 7)))
  (check-resident-growth
   #:bound (* 48 1024 1024)
   #:warm-up 10
   #:count 100
   (lambda ()
     (bytes->model honest)
     (check-refusals [(invalid "kernel-density-result"
                               "n-samples-fit: expected the tree's 20000 rows, got 7")
                      (bytes->model refused)]))))

(test-case "threads agree on a loaded model"
  (define m (reloaded (kernel-density-fit (noise 3000 4 #:seed 14) #:bandwidth 0.3 #:rtol 0.05)))
  (define asked (noise 500 4 #:seed 15))
  (check-threads-agree (lambda () (->data (kernel-density-score-samples m asked)))))

(test-case "a kernel density made by hand is the one a fit makes"
  (define fitted (kernel-density-fit three-rows))
  (define b (sealed (forged)))
  (define asked (list*->host-matrix '((0.5) (2.0) (-3.0))))
  (check-equal? (model->bytes fitted) b)
  (check-equal? (->data (kernel-density-score-samples (bytes->model b) asked))
                (->data (kernel-density-score-samples fitted asked))))

(define kernel-message "kernel: expected one of epanechnikov, exponential, gaussian, linear, tophat")

(define forged-problems
  `((((n-samples-fit 4)) "n-samples-fit: expected the tree's 3 rows, got 4")
    (((n-samples-fit ,int64-max)) ,(format "n-samples-fit: expected the tree's 3 rows, got ~a"
                                           int64-max))
    (((n-features-in 2)) "n-features-in: expected the tree's 1 columns, got 2")
    ,@(for/list ([bandwidth (in-list '(0.0 -0.0 -1.0 +nan.0 +inf.0))])
        `(((bandwidth ,bandwidth)) ,(format "bandwidth: expected a finite real of more than 0, got ~a"
                                            bandwidth)))
    (((kernel "cosine")) ,(string-append kernel-message ", got 'cosine"))
    (((kernel "\e[31mred")) ,(string-append kernel-message ", got a symbol of 8 characters"))
    ,@(for/list ([rtol (in-list '(-0.5 1.5 +nan.0 -inf.0))])
        `(((rtol ,rtol)) ,(format "rtol: expected a real from 0 to 1, got ~a" rtol)))
    ,@(map (match-lambda
             [(list overrides message) (list overrides (string-append "tree: " message))])
           rows-problems)))

(test-case "each forged problem of a kernel density is refused with its message"
  (check-all-refusals (map (match-lambda
                             [(list overrides message)
                              (cons (invalid "kernel-density-result" message)
                                    (lambda () (bytes->model (sealed (forged overrides)))))])
                           forged-problems)))

(define (by-hand #:tree [tree #f]
                 #:n-samples-fit [n-samples-fit 3]
                 #:n-features-in [n-features-in 1]
                 #:bandwidth [bandwidth 1.0]
                 #:kernel [kernel 'gaussian]
                 #:rtol [rtol 0.0])
  (match-define (assembled fitted _ _ _ _ _) (kernel-density-fit three-rows))
  (assembled (or tree fitted) n-samples-fit n-features-in bandwidth kernel rtol))

(test-case "a kernel density made by hand whose fields are wrong is refused where it is made"
  (check-equal? (kernel-density-result-n-samples-fit (by-hand)) 3)
  (check-refusals ["kernel-density-result: n-samples-fit: expected the tree's 3 rows, got 4"
                   (by-hand #:n-samples-fit 4)]
                  ["kernel-density-result: n-features-in: expected the tree's 1 columns, got 2"
                   (by-hand #:n-features-in 2)]
                  ["kernel-density-result: bandwidth: expected a finite real of more than 0, got 0.0"
                   (by-hand #:bandwidth 0.0)]
                  [(string-append "kernel-density-result: " kernel-message ", got 'cosine")
                   (by-hand #:kernel 'cosine)]
                  ["kernel-density-result: rtol: expected a real from 0 to 1, got 1.5"
                   (by-hand #:rtol 1.5)]))

(test-case "a kernel density made by hand with a field of the wrong type is refused in the field's name"
  (define (refusal message)
    (string-append "kernel-density-result: " message))
  (check-refusals
   [(refusal "tree: expected a tree of rows, got 'a") (by-hand #:tree 'a)]
   [(refusal "n-samples-fit: expected the tree's 3 rows, got 'a") (by-hand #:n-samples-fit 'a)]
   [(refusal "n-samples-fit: expected the tree's 3 rows, got 3.0") (by-hand #:n-samples-fit 3.0)]
   [(refusal "n-features-in: expected the tree's 1 columns, got 1.0") (by-hand #:n-features-in 1.0)]
   [(refusal "bandwidth: expected a flonum, got 'a") (by-hand #:bandwidth 'a)]
   [(refusal "bandwidth: expected a flonum, got 1") (by-hand #:bandwidth 1)]
   [(refusal "rtol: expected a flonum, got 'a") (by-hand #:rtol 'a)]
   [(refusal "rtol: expected a flonum, got 1/2") (by-hand #:rtol 1/2)]))

(test-case "a huge number in a kernel density made by hand is refused with a short message"
  (define (refusal message)
    (string-append "kernel-density-result: " message ", got " huge-shown))
  (check-cheap-refusals
   [(refusal "n-samples-fit: expected the tree's 3 rows") (by-hand #:n-samples-fit huge)]
   [(refusal "n-features-in: expected the tree's 1 columns") (by-hand #:n-features-in huge)]
   [(refusal "bandwidth: expected a flonum") (by-hand #:bandwidth huge)]
   [(refusal "rtol: expected a flonum") (by-hand #:rtol huge)]))

(test-case "an rtol of 1 or -0.0 and a subnormal bandwidth, which a fit keeps, load and save back"
  (for ([overrides (in-list '(((rtol 1.0)) ((rtol -0.0)) ((bandwidth 5e-324))))])
    (define b (sealed (forged overrides)))
    (check-equal? (model->bytes (bytes->model b)) b (format "~a" overrides))))

(test-refused-by-length 'kernel
                        (invalid "kernel-density-result"
                                 (string-append kernel-message ", got a symbol of 400000 characters"))
                        (sealed (forged `((kernel ,bars)))))

(test-case "a rows count no bytes stand behind ends early, under 1 MB allocated"
  (define b (sealed (forged `((rows ,(expt 2 40)) (values ())))))
  (check-cheap-refusals [(invalid "it ends early") (bytes->model b)]))

(define wide 100000)

(test-case "loading and scoring a model of 100,000 columns each allocate under 16 times its file's size"
  (define query (list*->host-matrix (list (make-list wide 0.5))))
  (for ([kernel (in-list kernels)])
    (define b
      (sealed (forged `((rows 1) (cols ,wide)
                                 (values ,(make-list wide 0.0))
                                 (n-samples-fit 1)
                                 (n-features-in ,wide)
                                 (kernel ,(symbol->string kernel))))))
    (check < (allocated (lambda () (bytes->model b))) (* 16 (bytes-length b)) (symbol->string kernel))
    (define m (bytes->model b))
    (check <
           (allocated (lambda () (kernel-density-score-samples m query)))
           (* 16 (bytes-length b))
           (symbol->string kernel))))

(test-case "hostile rows a fit accepts load and give the fitted log densities"
  (define chain
    (for/list ([i (in-range 1000)])
      (list (expt 2.0 (- i 1070)))))
  (for ([entry (in-list `(((,@(make-list 50 '(1 2)) ,@(make-list 30 '(3 -1))) ((0 0) (3 -1) (2 2)))
                          (((4 5)) ((0 0) (4 5)))
                          (,chain ((0.0) (1e-300) (1.0)))))])
    (match-define (list rows asked) entry)
    (define given (list*->host-matrix rows))
    (define Q (list*->host-matrix asked))
    (for ([kernel (in-list kernels)])
      (check-reloaded (lambda (m) (->data (kernel-density-score-samples m Q)))
                      (kernel-density-fit given #:kernel kernel #:bandwidth 0.5)
                      (symbol->string kernel)))))
