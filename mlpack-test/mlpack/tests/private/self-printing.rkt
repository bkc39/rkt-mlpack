#lang racket/base

(require (only-in racket/struct make-constructor-style-printer))

(provide (struct-out displaying)
         (struct-out half-hidden)
         (struct-out needing-unreadable)
         printing-by-event
         printing-parts
         printing-under
         (struct-out streamed)
         (struct-out writing)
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

(struct writing (parts)
  #:property prop:custom-write
  (lambda (v port _mode)
    (for ([part (in-list (writing-parts v))])
      (write part port))))

(struct displaying (parts)
  #:property prop:custom-write
  (lambda (v port _mode)
    (for ([part (in-list (displaying-parts v))])
      (display part port))))

(struct printing-under (parameter value parts)
  #:property prop:custom-write
  (lambda (v port _mode)
    (parameterize ([(printing-under-parameter v) (printing-under-value v)])
      (for ([part (in-list (printing-under-parts v))])
        (print part port)))))

(struct printing-by-event (text)
  #:property prop:custom-write
  (lambda (v port _mode) (sync (write-bytes-avail-evt (printing-by-event-text v) port))))

(struct needing-unreadable ()
  #:property prop:custom-write
  (lambda (_v port _mode)
    (unless (print-unreadable)
      (error "print-unreadable is #f"))
    (write-string "part" port)))

(struct bag (parts)
  #:property prop:custom-write
  (make-constructor-style-printer (lambda (_) 'bag) (lambda (v) (bag-parts v))))
