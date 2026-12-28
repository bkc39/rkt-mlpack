#lang racket/base

(require (only-in datasets/core dataset-table-column dataset-table-names load-dataset-table)
         mlpack/core
         (only-in mlpack/core/private/native most-threads)
         mlpack/mixture
         (only-in mlpack/model bytes->model model->bytes)
         (only-in mlpack/table table->host-matrix)
         (only-in racket/list append* first group-by last make-list rest shuffle)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-threads-agree noise)
         (only-in "private/mixtures.rkt"
                  both-types
                  by-hand
                  far-starts
                  fields
                  parameters
                  predictions
                  two-groups)
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/twin.rkt" check-near-largest))

(define (measured name class)
  (define table (load-dataset-table name))
  (table->host-matrix table #:columns (remove class (dataset-table-names table))))

(define (load-iris)
  (measured 'iris "species"))

(define (load-wine)
  (measured 'wine "cultivar"))

(test-case "the guide's fit of iris gives the species, chances, steps and densities it shows"
  (define iris (load-iris))
  (define species (vector->list (dataset-table-column (load-dataset-table 'iris) "species")))
  (define fitted (gaussian-mixture-fit iris #:n-components 3))
  (match-define (list labels probabilities _) (predictions fitted iris))
  (check-equal? (sort (map length (group-by values (map cons species labels))) <) '(5 45 50 50))
  (define unsure
    (for/list ([chances (in-list probabilities)]
               [flower (in-naturals)]
               #:do [(define sure (apply max chances))]
               #:when (< sure 0.9))
      (list flower sure)))
  (check-within unsure '((77 0.629427) (84 0.856135) (133 0.760692)) 1e-5)
  (check-equal? (gaussian-mixture-result-n-iter fitted) 17)
  (check-within
   (->data (gaussian-mixture-score-samples fitted
                                           (list*->host-matrix '((5.8 2.7 4.1 1.0) (9 4 1 3)))))
   '(-2.941184 -279.194)
   1e-3))

(define (ten-steps X start)
  (gaussian-mixture-fit X #:warm-start start #:max-iter 10 #:tol 0 #:reg-covar 0))

(define (start-of X covariance-type)
  (gaussian-mixture-fit X #:n-components 3 #:covariance-type covariance-type #:max-iter 0))

(define (check-parameters-near got want tolerance)
  (for ([g (in-list (parameters got))]
        [w (in-list (parameters want))])
    (check-near-largest g w tolerance)))

(test-case "no step lowers the likelihood"
  (define iris (load-iris))
  (for ([covariance-type (in-list both-types)])
    (define bounds
      (for/list ([steps (in-range 25)])
        (gaussian-mixture-result-lower-bound (gaussian-mixture-fit iris
                                                                   #:n-components 3
                                                                   #:covariance-type covariance-type
                                                                   #:max-iter steps
                                                                   #:tol 0
                                                                   #:reg-covar 0))))
    (check < (first bounds) (last bounds))
    (for ([before (in-list bounds)]
          [after (in-list (rest bounds))])
      (check >= after (- before 1e-12)))))

(test-case "a fit continued twice is the fit of as many steps, to the bit"
  (for* ([X (in-list (list (load-iris) (load-wine)))]
         [covariance-type (in-list both-types)])
    (define start (start-of X covariance-type))
    (define (continue fitted steps)
      (gaussian-mixture-fit X #:warm-start fitted #:tol 0 #:max-iter steps))
    (define whole (continue start 12))
    (define in-parts
      (for/fold ([fitted start]) ([_ (in-range 3)])
        (continue fitted 4)))
    (check-equal? (gaussian-mixture-result-n-iter whole) 12)
    (check-equal? (gaussian-mixture-result-n-iter in-parts) 4)
    (check-equal? (parameters in-parts) (parameters whole))
    (check-equal? (gaussian-mixture-result-lower-bound in-parts)
                  (gaussian-mixture-result-lower-bound whole))))

(test-case "a fit that converges is, to the bit, the fit of as many steps without a tolerance"
  (for* ([X (in-list (list (load-iris) (load-wine)))]
         [covariance-type (in-list both-types)])
    (define start (start-of X covariance-type))
    (define converged (gaussian-mixture-fit X #:warm-start start))
    (define steps (gaussian-mixture-result-n-iter converged))
    (check-true (gaussian-mixture-result-converged converged))
    (check-equal? (parameters (gaussian-mixture-fit X #:warm-start start #:tol 0 #:max-iter steps))
                  (parameters converged))))

(test-case "a fit that may take no step is the start it is given, to the bit"
  (define iris (load-iris))
  (for ([covariance-type (in-list both-types)])
    (define fitted
      (gaussian-mixture-fit iris #:n-components 3 #:covariance-type covariance-type #:max-iter 7))
    (define same (gaussian-mixture-fit iris #:warm-start fitted #:max-iter 0))
    (check-equal? (parameters same) (parameters fitted))
    (check-equal? (gaussian-mixture-result-lower-bound same)
                  (gaussian-mixture-result-lower-bound fitted))
    (check-equal? (gaussian-mixture-result-n-iter same) 0)
    (check-false (gaussian-mixture-result-converged same))
    (define clusters
      (gaussian-mixture-fit two-groups
                            #:n-components 2
                            #:covariance-type covariance-type
                            #:max-iter 0))
    (check-equal? (sort (->data (gaussian-mixture-result-means clusters)) < #:key first)
                  '((1.0) (11.0)))
    (check-equal? (gaussian-mixture-result-n-iter clusters) 0)))

(test-case "every fit has weights that add up to 1, continues, predicts and can be saved"
  (for* ([data+start (in-list (far-starts))]
         [max-iter (in-list '(1 100))])
    (match-define (list X start) data+start)
    (with-check-info
     (['start (fields start)] ['max-iter max-iter])
     (define fitted (gaussian-mixture-fit X #:warm-start start #:max-iter max-iter))
     (check-within (apply + (first (parameters fitted))) 1.0 1e-12)
     (check-true (gaussian-mixture-result? (gaussian-mixture-fit X #:warm-start fitted)))
     (check-equal? (map length (predictions fitted X)) '(6 6 6))
     (check-equal? (fields (bytes->model (model->bytes fitted))) (fields fitted)))))

(test-case "a fit that may take steps takes at least one"
  (for* ([data+start (in-list (far-starts))]
         [max-iter (in-list '(1 100))]
         [tol (in-list '(0 1e-3 1e308))])
    (match-define (list X start) data+start)
    (define fitted (gaussian-mixture-fit X #:warm-start start #:max-iter max-iter #:tol tol))
    (check >= (gaussian-mixture-result-n-iter fitted) 1)
    (check > (gaussian-mixture-result-lower-bound fitted) -inf.0)))

(test-case "a start gives its number of components and its type"
  (for ([covariance-type (in-list both-types)])
    (define start
      (gaussian-mixture-fit (noise 30 2) #:n-components 3 #:covariance-type covariance-type))
    (define other (noise 50 2 #:seed 2))
    (define by-keyword (gaussian-mixture-fit other #:warm-start start))
    (define by-params
      (gaussian-mixture-fit other #:params (gaussian-mixture-params #:warm-start start)))
    (check-equal? (map length (parameters by-keyword)) '(3 3 3))
    (check-equal? (host-matrix? (gaussian-mixture-result-covariances by-keyword))
                  (eq? covariance-type 'diag))
    (check-equal? (fields by-params) (fields by-keyword))))

(define (scaled v factor)
  (if (list? v)
      (map (lambda (x) (scaled x factor)) v)
      (* v factor)))

(test-case "samples in another unit give the same mixture in that unit"
  (define iris (load-iris))
  (for* ([covariance-type (in-list both-types)]
         [power (in-list '(7 -20))])
    (define factor (expt 2.0 power))
    (define start (start-of iris covariance-type))
    (define (converted m)
      (match-define (list weights means covariances) (parameters m))
      (list weights (scaled means factor) (scaled covariances (* factor factor))))
    (define X (list*->host-matrix (scaled (->data iris) factor)))
    (define fitted (ten-steps iris start))
    (define other (ten-steps X (apply by-hand covariance-type (converted start))))
    (for ([got (in-list (parameters other))]
          [want (in-list (converted fitted))])
      (check-near-largest got want 1e-12))
    (check-within (->data (gaussian-mixture-predict-proba other X))
                  (->data (gaussian-mixture-predict-proba fitted iris))
                  1e-12)
    (check-within (+ (gaussian-mixture-result-lower-bound other) (* power 4 (log 2)))
                  (gaussian-mixture-result-lower-bound fitted)
                  1e-9)))

(test-case "neither the order of the samples nor fitting each twice changes the mixture"
  (define iris (load-iris))
  (define rows (->data iris))
  (for ([covariance-type (in-list both-types)])
    (define start (start-of iris covariance-type))
    (define fitted (ten-steps iris start))
    (define shuffled
      (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
        (random-seed 3)
        (shuffle rows)))
    (for ([other (in-list (list shuffled (append rows rows)))])
      (check-parameters-near (ten-steps (list*->host-matrix other) start) fitted 1e-12))))

(define (everything X fitted)
  (define-values (rows components) (gaussian-mixture-sample fitted 100))
  (list (fields fitted) (predictions fitted X) (->data rows) (->data components)))

(test-case "a fit, its predictions and its samples are the same bits on any number of threads"
  (define X (noise 20000 10))
  (define wide (noise 40 400))
  (for* ([covariance-type (in-list both-types)]
         [(samples k) (in-parallel (list X wide) '(5 2))])
    (check-threads-agree (lambda ()
                           (everything samples
                                       (gaussian-mixture-fit samples
                                                             #:n-components k
                                                             #:covariance-type covariance-type
                                                             #:max-iter 5)))
                         #:check check-equal?
                         #:threads (list 1 2 (min 8 most-threads)))))

(test-case "a sample's prediction is the same bits alone and among others"
  (define rows (cons (make-list 6 1e6) (->data (noise 1000 6))))
  (define X (list*->host-matrix rows))
  (for ([covariance-type (in-list both-types)])
    (define fitted (gaussian-mixture-fit X #:n-components 3 #:covariance-type covariance-type))
    (match-define (list labels probabilities log-densities) (predictions fitted X))
    (define alone
      (for/list ([row (in-list rows)])
        (append* (predictions fitted (list*->host-matrix (list row))))))
    (check-equal? alone (map list labels probabilities log-densities))))

(test-case "no call changes what it is given"
  (define X (noise 60 3))
  (define rows (->data X))
  (for ([covariance-type (in-list both-types)])
    (define fitted
      (gaussian-mixture-fit X #:n-components 2 #:covariance-type covariance-type #:max-iter 2))
    (define before (fields fitted))
    (gaussian-mixture-fit X #:warm-start fitted)
    (predictions fitted X)
    (gaussian-mixture-sample fitted 10)
    (check-equal? (fields fitted) before)
    (check-equal? (->data X) rows)))

(test-case "a set of parameters gives the fit its keywords give, and a keyword beside it wins"
  (define X (noise 60 3))
  (define params
    (gaussian-mixture-params #:n-components 3
                             #:covariance-type 'diag
                             #:tol 1e-5
                             #:reg-covar 1e-3
                             #:max-iter 9
                             #:random-state 4))
  (define (by-keywords k)
    (fields (gaussian-mixture-fit X
                                  #:n-components k
                                  #:covariance-type 'diag
                                  #:tol 1e-5
                                  #:reg-covar 1e-3
                                  #:max-iter 9
                                  #:random-state 4)))
  (check-equal? (fields (gaussian-mixture-fit X #:params params)) (by-keywords 3))
  (check-equal? (fields (gaussian-mixture-fit X #:params params #:n-components 2)) (by-keywords 2)))
