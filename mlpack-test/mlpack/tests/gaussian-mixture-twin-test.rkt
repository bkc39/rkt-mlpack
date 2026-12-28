#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in racket/match match-define match-lambda)
         (only-in racket/promise delay force)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/mixtures.rkt" by-hand fields predictions)
         (only-in "private/twin.rkt"
                  ask-one
                  ask-twin
                  check-defaults
                  check-near-largest
                  rows-of
                  test-twin))

(define-runtime-path gaussian_mixture.py "python/gaussian_mixture.py")

(define both-types '("full" "diag"))

(define stopped-by-tol '((1e-3 100) (1e-3 3) (1e-3 17) (1e-8 1000) (0.1 100)))
(define stopped-by-limit '((0 1) (0 5) (0 20)))

(define (start-requests)
  (for*/list ([(data k) (in-parallel '("iris" "wine" "digits" "overlapping") '(3 3 10 12))]
              [covariance-type (in-list both-types)])
    (hasheq 'ask "started" 'data data 'n-components k 'covariance-type covariance-type)))

(define (fit-request request start)
  (hash-set* request 'ask "fitted" 'start start 'limits (append stopped-by-tol stopped-by-limit)))

(define (fit-ours X request limits)
  (match-define (hash* ['covariance-type covariance-type] ['start start]) request)
  (match-define (hash* ['weights weights] ['means means] ['covariances covariances]) start)
  (match-define (list tol max-iter) limits)
  (gaussian-mixture-fit X
                        #:warm-start
                        (by-hand (string->symbol covariance-type) weights means covariances)
                        #:tol tol
                        #:max-iter max-iter))

(struct answered (request limits X fitted theirs))

(define answers
  (delay
    (define asked (start-requests))
    (define requests (map fit-request asked (ask-twin gaussian_mixture.py asked)))
    (for*/list ([(request all-theirs) (in-parallel requests (ask-twin gaussian_mixture.py requests))]
                [X (in-value (list*->host-matrix (rows-of gaussian_mixture.py
                                                          (hash-ref request 'data))))]
                [(limits theirs) (in-parallel (hash-ref request 'limits) all-theirs)])
      (answered (hash-remove request 'start) limits X (fit-ours X request limits) theirs))))

(define (check-against-scikit-learn check)
  (for ([answer (in-list (force answers))])
    (match-define (answered request limits X fitted theirs) answer)
    (with-check-info (['request request] ['limits limits]) (check limits X fitted theirs))))

(test-twin "weights, means and covariances are scikit-learn's from the same start"
  (check-against-scikit-learn
   (lambda (_limits _X fitted theirs)
     (match-define (list weights means covariances _ _ _) (fields fitted))
     (check-near-largest weights (hash-ref theirs 'weights) 1e-10)
     (check-near-largest means (hash-ref theirs 'means) 1e-8)
     (check-near-largest covariances (hash-ref theirs 'covariances) 1e-10))))

(test-twin "a fit takes scikit-learn's number of steps, and converges where it does"
  (check-against-scikit-learn (lambda (limits _X fitted theirs)
                                (match-define (hash* ['n-iter n-iter] ['converged converged]) theirs)
                                (unless (member limits stopped-by-limit)
                                  (check-equal? (gaussian-mixture-result-n-iter fitted) n-iter)
                                  (check-equal? (gaussian-mixture-result-converged fitted)
                                                converged)))))

(test-twin "the lower bound is scikit-learn's score of the fitted samples"
  (check-against-scikit-learn
   (lambda (_limits _X fitted theirs)
     (check-within (gaussian-mixture-result-lower-bound fitted) (hash-ref theirs 'score) 1e-9))))

(test-twin "labels, probabilities and log densities are scikit-learn's"
  (check-against-scikit-learn (lambda (_limits X fitted theirs)
                                (match-define (list labels probabilities log-densities)
                                  (predictions fitted X))
                                (check-equal? labels (hash-ref theirs 'labels))
                                (check-within probabilities (hash-ref theirs 'probabilities) 1e-9)
                                (check-within log-densities (hash-ref theirs 'log-densities) 1e-7))))

(define first-mean
  (match-lambda
    [(list _ (list mean _ ...) _) mean]))

(define (by-first-mean . parameters)
  (apply map list (sort (apply map list parameters) < #:key first-mean)))

(test-twin "a fit from no start finds the components scikit-learn's finds"
  (define X (list*->host-matrix (rows-of gaussian_mixture.py "blobs")))
  (for ([covariance-type (in-list both-types)])
    (define fitted
      (gaussian-mixture-fit X
                            #:n-components 12
                            #:covariance-type (string->symbol covariance-type)
                            #:random-state 0))
    (define theirs
      (ask-one
       gaussian_mixture.py
       (hasheq 'ask "fitted_alone" 'data "blobs" 'n-components 12 'covariance-type covariance-type)))
    (match-define (list weights means covariances _ _ _) (fields fitted))
    (for ([got (in-list (by-first-mean weights means covariances))]
          [key (in-list '(weights means covariances))])
      (check-near-largest got (hash-ref theirs key) 1e-6))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults gaussian_mixture.py (gaussian-mixture-params)))
