#lang racket/base

(require (only-in racket/struct make-constructor-style-printer))

(provide (struct-out half-hidden)
         printing-parts
         (struct-out streamed)
         (struct-out bag)
         (struct-out point))

(struct point (x y) #:transparent)

(struct hiding (secret)) ;; noqa
(struct half-hidden hiding (shown) #:transparent)

(struct streamed (count text)
  #:property prop:custom-write
  (lambda (v port _mode)
    (for ([_ (in-range (streamed-count v))])
      (write-bytes (streamed-text v) port))))

(struct printing-parts (parts)
  #:property prop:custom-write
  (lambda (v port mode)
    (for ([part (in-list (printing-parts-parts v))])
      (print part port (if (eqv? mode 1) 1 0)))))

(struct bag (parts)
  #:property prop:custom-write
  (make-constructor-style-printer (lambda (_) 'bag) (lambda (v) (bag-parts v))))
