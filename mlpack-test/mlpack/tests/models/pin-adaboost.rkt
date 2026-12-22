#lang racket/base

;; Writes pins/adaboost-classifier.rktd when it is absent: what AdaBoost gave for
;; each fit before its vote moved out of mlpack's model. Never rewritten.

(require (for-syntax racket/base)
         mlpack
         (only-in racket/file make-directory*)
         (only-in racket/list range)
         (only-in racket/match match)
         (only-in racket/runtime-path define-runtime-path)
         (only-in "../private/laws.rkt" noise)
         (only-in "../private/twin.rkt" ask-one))

(provide pin-fits
         pin-observe
         pins-path)

(define-runtime-path pins "pins")
(define pins-path (build-path pins "adaboost-classifier.rktd"))
(define-runtime-path adaboost.py "../python/adaboost.py")

(define pin-fits
  '([stumps-gini (blobs 256 4 1) (blobs 300 4 6) ([n-estimators 50] [criterion gini])]
    [stumps-entropy (blobs 256 4 1) (blobs 300 4 6) ([n-estimators 50] [criterion entropy])]
    [depth-3-by-20 (blobs 256 4 1) (blobs 300 4 6) ([n-estimators 20] [max-depth 3])]
    [chain-of-3000-by-2 (chain 3000) (chain 300) ([n-estimators 2] [max-depth #f])]
    [ties-by-30 (ties 64) (ties 30) ([n-estimators 30] [max-depth 2])]
    [one-class (one-class 4) (one-class 4) ([n-estimators 5])]
    [seven-columns-depth-4-by-100
     (blobs 500 7 3)
     (blobs 300 7 9)
     ([n-estimators 100] [max-depth 4] [criterion entropy])]
    [cancer-gini-50 (twin "cancer") (twin "cancer") ([n-estimators 50] [criterion gini])]
    [cancer-gini-200 (twin "cancer") (twin "cancer") ([n-estimators 200] [criterion gini])]
    [cancer-entropy-50 (twin "cancer") (twin "cancer") ([n-estimators 50] [criterion entropy])]
    [cancer-entropy-200 (twin "cancer") (twin "cancer") ([n-estimators 200] [criterion entropy])]
    [made-gini-50 (twin "made") (twin "made") ([n-estimators 50] [criterion gini])]
    [made-gini-200 (twin "made") (twin "made") ([n-estimators 200] [criterion gini])]
    [made-entropy-50 (twin "made") (twin "made") ([n-estimators 50] [criterion entropy])]
    [made-entropy-200 (twin "made") (twin "made") ([n-estimators 200] [criterion entropy])]
    [cancer-gini-depth-3
     (twin "cancer")
     (twin "cancer")
     ([n-estimators 50] [criterion gini] [max-depth 3])]
    [cancer-entropy-depth-3
     (twin "cancer")
     (twin "cancer")
     ([n-estimators 50] [criterion entropy] [max-depth 3])]
    [made-gini-depth-3 (twin "made") (twin "made") ([n-estimators 50] [criterion gini] [max-depth 3])]
    [made-entropy-depth-3
     (twin "made")
     (twin "made")
     ([n-estimators 50] [criterion entropy] [max-depth 3])]
    [six (twin "six") (twin "six") ([n-estimators 2])]
    [perfect-fourth (twin "perfect-fourth") (twin "perfect-fourth") ([n-estimators 10] [max-depth 2])]
    [perfect-third (twin "perfect-third") (twin "perfect-third") ([n-estimators 10] [max-depth 2])]))

(define (labelled rows y)
  (values (list*->host-matrix rows) y))

(define (twin-split data)
  (match (ask-one adaboost.py (hasheq 'ask "rows_and_labels" 'data data))
    [(hash* ['X X] ['y y] ['queries queries] ['truth truth])
     (values (list*->host-matrix X) y (list*->host-matrix queries) truth)]))

(define (data spec fitting?)
  (match spec
    [`(blobs ,rows ,cols ,seed)
     (define X (noise rows cols #:seed seed))
     (values X
             (for/list ([row (in-list (host-matrix->list* X))])
               (match row
                 [(list a b c _ ...) (if (> (+ a (* b c)) 0.75) 1 0)]
                 [(list a _ ...) (if (> a 0.5) 1 0)])))]
    [`(chain ,n) (labelled (map list (range n)) (map (lambda (i) (modulo i 2)) (range n)))]
    [`(ties ,n)
     (labelled (map (lambda (i) (list (modulo i 3) (modulo i 2))) (range n))
               (map (lambda (i) (modulo (quotient i 2) 2)) (range n)))]
    [`(one-class ,n) (labelled (map list (range n)) (map (lambda (_) 0) (range n)))]
    [`(twin ,name)
     (define-values (X y queries truth) (twin-split name))
     (if fitting?
         (values X y)
         (values queries truth))]))

(define (fit-of X y options)
  (define sorted
    (sort (for/list ([option (in-list options)])
            (match option
              [(list name value) (cons (string->keyword (symbol->string name)) value)]))
          keyword<?
          #:key car))
  (keyword-apply adaboost-classifier-fit (map car sorted) (map cdr sorted) (list X y)))

;; The labels, probabilities and weights of one fit, as the pin holds them.
(define (pin-observe fit)
  (match fit
    [(list _ fitted-on queried options)
     (define-values (X y) (data fitted-on #t))
     (define-values (Q _) (data queried #f))
     (define fitted (fit-of X y options))
     (hasheq 'labels (adaboost-classifier-predict fitted Q)
             'probabilities (host-matrix->list* (adaboost-classifier-predict-proba fitted Q))
             'weights (host-vector->list (adaboost-classifier-result-estimator-weights fitted)))]))

(module+ main
  (unless (file-exists? pins-path)
    (make-directory* pins)
    (call-with-output-file pins-path
                           (lambda (out)
                             (displayln "(" out)
                             (for ([fit (in-list pin-fits)])
                               (write (cons (car fit) (pin-observe fit)) out)
                               (newline out))
                             (displayln ")" out)))))
