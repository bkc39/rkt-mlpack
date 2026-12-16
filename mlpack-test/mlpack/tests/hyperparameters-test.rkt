#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         rackunit)

(define-hyperparameters widget-params
  [size 3]
  [scale (* 2 size)]
  [label "w"])

(define/who (widget who X #:hyperparameters widget-params #:extra [extra 0])
  (list who X size scale label extra))

(test-case "a table makes a set of parameters"
  (check-equal? (widget-params) (hasheq 'size 3 'scale 6 'label "w"))
  (check-equal? (widget-params #:size 5) (hasheq 'size 5 'scale 10 'label "w"))
  (check-equal? (widget-params (widget-params #:size 5) #:label #f)
                (hasheq 'size 5 'scale 10 'label #f))
  (check-equal? (map widget-params (list #f)) (list (widget-params)))
  (check-equal? (object-name widget-params) 'widget-params))

(test-case "define/who binds its name and the table's parameters"
  (check-equal? (widget 1) '(widget 1 3 6 "w" 0))
  (check-equal? (widget 1 #:scale 7 #:extra 2) '(widget 1 3 7 "w" 2))
  (define params (widget-params #:size 5))
  (check-equal? (widget 1 #:params params) '(widget 1 5 10 "w" 0))
  (check-equal? (widget 1 #:params params #:size 1 #:label 'x) '(widget 1 1 10 x 0)))

(test-case "a bad set of parameters is refused"
  (define (refused message params)
    (check-exn (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) message)))
               (lambda () (widget 1 #:params params))))
  (refused "widget: params: expected a hash from widget-params, got 7" 7)
  (refused "widget: params: widget-params has no parameter colour"
           (hash-set (widget-params) 'colour 'red))
  (refused "widget: params: missing the widget-params parameter scale"
           (hash-remove (widget-params) 'scale)))
