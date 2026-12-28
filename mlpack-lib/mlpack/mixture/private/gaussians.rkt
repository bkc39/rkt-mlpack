#lang racket/base

(require (only-in ffi/unsafe
                  _double
                  _fun
                  _int
                  _int64
                  _pointer
                  define-cstruct
                  memcpy
                  void/reference-sink)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  copy-matrix
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-matrix?
                  host-vector-length
                  host-vector-memory
                  host-vector-ref)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/saved
                  codec
                  codec-read
                  codec-write
                  cursor-take!
                  float64-matrix-codec
                  list-of-codec
                  raise-expected
                  raise-problem)
         (only-in mlpack/core/private/scalars all-finite? float64-matrix? shares-problem))

(provide _gaussians-pointer
         block->covariances
         call-with-gaussians
         copied-block
         covariances-codec
         gaussians-problem
         mixture-problem)

(define-cstruct _gaussians
  ([weights _pointer]
   [means _pointer]
   [covariances _pointer]
   [n-components _int64]
   [n-features _int64]
   [diagonal _int64])
  #:malloc-mode 'atomic-interior)

(define-native mlpackrkt-gaussians-check
               (_fun #:blocking? #t _pointer _gaussians-pointer _pointer _pointer -> _int))

(define covariances-expected "a float64 host-matrix, or a list of them")

(define (covariances? v)
  (or (float64-matrix? v) (and (list? v) (andmap float64-matrix? v))))

;; A block holds the covariances as C reads them: k x d variances, or k x d².
(define (packed covariances)
  (define cells
    (for/first ([c (in-list covariances)])
      (* (host-matrix-rows c) (host-matrix-cols c))))
  (define block (blank-matrix (length covariances) cells))
  (for ([c (in-list covariances)]
        [i (in-naturals)])
    (memcpy (host-matrix-memory block) (* i cells) (host-matrix-memory c) cells _double))
  block)

(define (copied-block covariances)
  (if (host-matrix? covariances)
      (copy-matrix covariances)
      (packed covariances)))

(define (block->covariances block cols #:diagonal? diagonal?)
  (define cells (* cols cols))
  (cond
    [diagonal? block]
    [else
     (for/list ([i (in-range (host-matrix-rows block))])
       (define c (blank-matrix cols cols))
       (memcpy (host-matrix-memory c) 0 (host-matrix-memory block) (* i cells) cells _double)
       c)]))

(define (call-with-gaussians who weights means covariances entry)
  (define diagonal? (host-matrix? covariances))
  (define block
    (if diagonal?
        covariances
        (packed covariances)))
  (define gaussians
    (make-gaussians (and weights (host-vector-memory weights))
                    (host-matrix-memory means)
                    (host-matrix-memory block)
                    (host-matrix-rows means)
                    (host-matrix-cols means)
                    (if diagonal? 1 0)))
  (call-native who
               (lambda (call)
                 (begin0 (entry call gaussians)
                   (void/reference-sink weights means block gaussians)))))

(define (flaw-problem means covariances noun)
  (define component (blank-vector 1 'int64))
  (define why (blank-vector 1 'int64))
  (call-with-gaussians 'gaussians
                       #f
                       means
                       covariances
                       (lambda (call gaussians)
                         (mlpackrkt-gaussians-check call
                                                    gaussians
                                                    (host-vector-memory component)
                                                    (host-vector-memory why))))
  (define (flaw text)
    (format "covariances: ~a ~a is not ~a" noun (host-vector-ref component 0) text))
  (case (host-vector-ref why 0)
    [(0) #f]
    [(1) (flaw "symmetric")]
    [else (flaw "positive definite")]))

(define (shape-problem covariances rows cols noun)
  (cond
    [(host-matrix? covariances)
     (define got-rows (host-matrix-rows covariances))
     (define got-cols (host-matrix-cols covariances))
     (and (not (and (= got-rows rows) (= got-cols cols)))
          (format "covariances: expected the shape of means, ~a by ~a, got ~a by ~a"
                  rows
                  cols
                  got-rows
                  got-cols))]
    [(not (= (length covariances) rows))
     (format "covariances: expected one matrix for each ~a, ~a in all, got ~a"
             noun
             rows
             (length covariances))]
    [else
     (for/first ([c (in-list covariances)]
                 [i (in-naturals)]
                 #:unless (and (= (host-matrix-rows c) cols) (= (host-matrix-cols c) cols)))
       (format "covariances: expected ~a by ~a for ~a ~a, got ~a by ~a"
               cols
               cols
               noun
               i
               (host-matrix-rows c)
               (host-matrix-cols c)))]))

(define weights-sum-tolerance 1e-8)

;; What is wrong with count Gaussians, or #f. means is a float64 matrix, and the messages call
;; a Gaussian by noun.
(define (gaussians-problem count means covariances #:noun noun)
  (define rows (host-matrix-rows means))
  (define cols (host-matrix-cols means))
  (cond
    [(covariances-problem covariances)]
    [(not (= rows count)) (format "means: expected ~a rows, one for each ~a, got ~a" count noun rows)]
    [(zero? cols) "means: expected at least 1 column, got 0"]
    [(not (all-finite? means)) "means: expected finite values"]
    [(shape-problem covariances rows cols noun)]
    [(not (if (host-matrix? covariances)
              (all-finite? covariances)
              (andmap all-finite? covariances)))
     "covariances: expected finite values"]
    [else (flaw-problem means covariances noun)]))

(define (covariances-problem covariances)
  (and (not (covariances? covariances))
       (string-append "covariances: expected " covariances-expected)))

;; The same of a mixture's parameters. weights and means are float64 arrays.
(define (mixture-problem weights means covariances)
  (define components (host-vector-length weights))
  (cond
    [(covariances-problem covariances)]
    [(zero? components) "weights: expected at least 1 element, got 0"]
    [(shares-problem 'weights weights weights-sum-tolerance)]
    [else (gaussians-problem components means covariances #:noun "component")]))

(define matrices-codec (list-of-codec float64-matrix-codec))

(define covariances-codec
  (codec covariances-expected
         9
         (lambda (who where v)
           (unless (covariances? v)
             (raise-expected who where covariances-expected v)))
         (lambda (who v out)
           (define full? (list? v))
           (write-byte (if full? 1 0) out)
           ((codec-write (if full? matrices-codec float64-matrix-codec)) who v out))
         (lambda (who in)
           (define kind (bytes-ref (cursor-take! who in 1) 0))
           (case kind
             [(0) ((codec-read float64-matrix-codec) who in)]
             [(1) ((codec-read matrices-codec) who in)]
             [else (raise-problem who "a kind of ~a" kind)]))))
