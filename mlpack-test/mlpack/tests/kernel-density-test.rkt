#lang racket/base

(require mlpack/core
         mlpack/density
         (only-in racket/list range)
         (only-in racket/math pi)
         rackunit
         (only-in "private/laws.rkt" check-refusals check-threads-agree noise)
         (only-in "private/twin.rkt" check-close))

(define kernels '(gaussian tophat epanechnikov exponential linear))

(define origin (list*->host-matrix '((0))))

(define (log-densities fitted rows)
  (host-vector->list (kernel-density-score-samples fitted (list*->host-matrix rows))))

(define (densities kernel bandwidth xs)
  (map exp
       (log-densities (kernel-density-fit origin #:kernel kernel #:bandwidth bandwidth)
                      (map list xs))))

(test-case "one sample's density is its kernel"
  (define xs '(0 1 -1.5 2 5))
  (define (expected density)
    (for/list ([x (in-list xs)])
      (define u (/ (abs x) 2.0))
      (if (< u 1)
          (/ (density u) 2)
          0.0)))
  (check-close (densities 'gaussian 2 xs)
               (for/list ([x (in-list xs)])
                 (/ (exp (* -1/8 x x)) (sqrt (* 8 pi)))))
  (check-close (densities 'exponential 2 xs)
               (for/list ([x (in-list xs)])
                 (/ (exp (* -1/2 (abs x))) 4)))
  (check-close (densities 'tophat 2 xs) (expected (lambda (_u) 1/2)))
  (check-close (densities 'epanechnikov 2 xs) (expected (lambda (u) (* 3/4 (- 1 (* u u))))))
  (check-close (densities 'linear 2 xs) (expected (lambda (u) (- 1 u)))))

;; A sum over a fine grid of cells.
(test-case "densities sum to 1 in one, two and three columns"
  (define (grid cols step reach)
    (for/fold ([points '(())]) ([_ (in-range cols)])
      (for*/list ([point (in-list points)]
                  [x (in-list (range (+ (- reach) (/ step 2)) reach step))])
        (cons x point))))
  (for* ([settings (in-list '((1 0.01 12) (2 0.1 8) (3 0.25 5)))]
         [kernel (in-list kernels)])
    (define-values (cols step reach) (apply values settings))
    (define fitted
      (kernel-density-fit (list*->host-matrix (list (build-list cols (lambda (_i) 0))
                                                    (build-list cols (lambda (_i) 0.5))))
                          #:kernel kernel
                          #:bandwidth (if (memq kernel '(gaussian exponential)) 0.5 2.0)))
    (check-within (* (expt step cols)
                     (apply + (map exp (log-densities fitted (grid cols step reach)))))
                  1.0
                  0.02
                  (format "~a in ~a columns" kernel cols))))

(test-case "the density is the average of each sample's"
  (define X (noise 300 3))
  (define queries (noise 40 3 #:seed 2))
  (for ([kernel (in-list kernels)])
    (define whole (kernel-density-fit X #:kernel kernel #:bandwidth 0.4))
    (define parts
      (for/list ([row (in-list (host-matrix->list* X))])
        (define part
          (kernel-density-fit (list*->host-matrix (list row)) #:kernel kernel #:bandwidth 0.4))
        (map exp (host-vector->list (kernel-density-score-samples part queries)))))
    (check-close (map exp (host-vector->list (kernel-density-score-samples whole queries)))
                 (for/list ([values (in-list (apply map list parts))])
                   (/ (apply + values) 300)))))

(test-case "far from every sample, a density has a logarithm or is 0"
  (for ([kernel (in-list kernels)])
    (define found (log-densities (kernel-density-fit origin #:kernel kernel) '((1e5))))
    (check-close found
                 (case kernel
                   [(gaussian) (list (- -5e9 (* 1/2 (log (* 2 pi)))))]
                   [(exponential) (list (- -1e5 (log 2)))]
                   [else '(-inf.0)]))))

(test-case "a score is the sum of the rows'"
  (define fitted (kernel-density-fit (noise 50 2)))
  (define queries (noise 20 2 #:seed 2))
  (check-close (list (kernel-density-score fitted queries))
               (list (apply + (host-vector->list (kernel-density-score-samples fitted queries))))))

(test-case "a rule chooses the bandwidth from the size"
  (define X (noise 100 3))
  (define (bandwidth-of given)
    (kernel-density-result-bandwidth (kernel-density-fit X #:bandwidth given)))
  (check-close (map bandwidth-of '(scott silverman 1/2)) (list (expt 100 -1/7) (expt 125 -1/7) 0.5)))

(test-case "a rule chooses a bandwidth for one sample"
  (define X (list*->host-matrix '((0 0))))
  (for ([rule (in-list '(scott silverman))])
    (define fitted (kernel-density-fit X #:bandwidth rule))
    (check-equal? (kernel-density-result-bandwidth fitted) 1.0)
    (check-close (log-densities fitted '((0 0))) (list (- (log (* 2 pi)))))))

(test-case "a tolerance bounds the relative error"
  (define X (noise 2000 2))
  (define queries (noise 100 2 #:seed 2))
  (define (with-tolerance rtol)
    (host-vector->list
     (kernel-density-score-samples (kernel-density-fit X #:bandwidth 0.1 #:rtol rtol) queries)))
  (define exact (with-tolerance 0))
  (define loose (with-tolerance 0.1))
  (check-not-equal? exact loose)
  (for ([e (in-list exact)]
        [l (in-list loose)])
    (check-true (<= (abs (- (exp (- l e)) 1)) 0.1))))

(test-case "a model answers side by side on any number of threads"
  (define fitted (kernel-density-fit (noise 1000 3) #:bandwidth 0.2))
  (check-threads-agree
   (lambda () (host-vector->list (kernel-density-score-samples fitted (noise 500 3 #:seed 2))))))

(test-case "a model keeps its size and parameters"
  (define fitted (kernel-density-fit (noise 7 2)))
  (check-true (kernel-density-result? fitted))
  (check-equal? (kernel-density-result-n-samples-fit fitted) 7)
  (check-equal? (kernel-density-result-n-features-in fitted) 2)
  (define params (kernel-density-params #:kernel 'linear #:bandwidth 3 #:rtol 0.5))
  (define-values (by-set by-keywords)
    (values (kernel-density-fit origin #:params params)
            (kernel-density-fit origin #:kernel 'linear #:bandwidth 3 #:rtol 0.5)))
  (check-equal? (log-densities by-set '((1) (4))) (log-densities by-keywords '((1) (4)))))

(test-case "refusals name their argument"
  (define fitted (kernel-density-fit origin))
  (define (bandwidth-refusal given)
    (format
     "kernel-density-fit: bandwidth: expected a finite real of more than 0, scott or silverman, got ~e"
     given))
  (check-refusals
   ["kernel-density-fit: X: expected a host-matrix, got 5" (kernel-density-fit 5)]
   ["kernel-density-fit: X: expected finite values, got +inf.0 at row 0, column 0"
    (kernel-density-fit (list*->host-matrix '((+inf.0))))]
   [(bandwidth-refusal 0) (kernel-density-fit origin #:bandwidth 0)]
   [(bandwidth-refusal +inf.0) (kernel-density-fit origin #:bandwidth +inf.0)]
   [(bandwidth-refusal 'wide) (kernel-density-fit origin #:bandwidth 'wide)]
   [(string-append "kernel-density-fit: kernel: expected one of epanechnikov, exponential, gaussian, "
                   "linear, tophat, got 'cosine")
    (kernel-density-fit origin #:kernel 'cosine)]
   ["kernel-density-fit: rtol: expected a real from 0 to 1, got 2"
    (kernel-density-fit origin #:rtol 2)]
   ["kernel-density-score-samples: result: expected a kernel-density-result, got 5"
    (kernel-density-score-samples 5 origin)]
   ["kernel-density-score-samples: X: expected a host-matrix, got #f"
    (kernel-density-score-samples fitted #f)]
   ["kernel-density-score: X: expected 1 columns, got 2"
    (kernel-density-score fitted (list*->host-matrix '((1 2))))]))
