#lang racket/base

(require (only-in racket/fixnum fxvector-copy fxvector-length fxvector?)
         (only-in racket/flonum flvector-copy flvector-length flvector?)
         (only-in racket/match match)
         (only-in racket/symbol symbol->immutable-string))

(provide bounded-format
         written)

(struct text (content)
  #:property prop:custom-write
  (lambda (t port _mode) (write-string (text-content t) port)))

;; A cut hash: a copy that is a hash could print the part that was cut first.
(struct hash-text text () #:property prop:custom-print-quotable 'always)

(define (hash->text v entries)
  (define out (open-output-string))
  (write-string (hash-tag v) out)
  (print entries out 1)
  (hash-text (get-output-string out)))

(define (hash-tag v)
  (cond
    [(hash-eq? v) "#hasheq"]
    [(hash-eqv? v) "#hasheqv"]
    [(hash-equal-always? v) "#hashalw"]
    [else "#hash"]))

(define (symbol-length v)
  (string-length (symbol->immutable-string v)))

(define (symbol-prefix v start end)
  (string->symbol (substring (symbol->immutable-string v) start end)))

(define cycle (text "#<cycle>"))

(define (bits n)
  (if (exact? n)
      (for/sum ([part (in-list (list (real-part n) (imag-part n)))])
               (+ (integer-length (numerator part)) (sub1 (integer-length (denominator part)))))
      0))

;; Racket searches a whole value for cycles before it prints the first character,
;; so a port that stops early bounds nothing: the value itself must be cut. Each
;; part counted prints at least one character, so a copy that ran out of `most`
;; parts is longer than the message shows. A value that fits is returned as it is.
(define (excerpt v most)
  (define left most)
  (define cut? #f)
  (define copies (make-hasheq))

  (define (spend! n)
    (set! left (max 0 (- left n))))

  (define (cut! part)
    (set! cut? #t)
    part)

  (define (clipped length-of prefix part)
    (if (> (length-of part) most)
        (cut! (prefix part 0 most))
        part))

  (define (copy part)
    (cond
      [(zero? left) (cut! '())]
      [else
       (spend! 1)
       (or (hash-ref copies part #f)
           (let ()
             (hash-set! copies part cycle)
             (define copied (copy-parts part))
             (hash-set! copies part copied)
             copied))]))

  (define (copy-all parts)
    (for/vector ([part (in-vector parts)]
                 #:final (zero? left))
      (copy part)))

  (define (copy-parts whole)
    (match whole
      [(cons first rest) (cons (copy first) (copy rest))]
      [(mcons first rest) (mcons (copy first) (copy rest))]
      [(box content) (box (copy content))]
      [(? vector?) (copy-all whole)]
      [(? string?) (clipped string-length substring whole)]
      [(? symbol?) (clipped symbol-length symbol-prefix whole)]
      [(? bytes?) (clipped bytes-length subbytes whole)]
      [(? flvector?) (clipped flvector-length flvector-copy whole)]
      [(? fxvector?) (clipped fxvector-length fxvector-copy whole)]
      [(? number?)
       (if (> (bits whole) most)
           (cut! (text (format "#<exact number of more than ~a bits>" most)))
           whole)]
      [(? hash?)
       #:when (hash-strong? whole)
       (hash->text whole
                   (for/list ([(key value) (in-hash whole)]
                              #:final (zero? left))
                     (cons (copy key) (copy value))))]
      [(? struct-type?) whole]
      [(? custom-write?) (text (written-by whole))]
      [(? struct?) (copy-all (struct->vector whole))]
      [_ whole]))

  (define (written-by whole)
    (define out (open-output-bytes))
    (let/ec stop
      (define (stop-when-full)
        (when (or (zero? left) (> (file-position out) most))
          (set! cut? #t)
          (stop (void))))
      (define port
        (make-output-port 'refusal
                          always-evt
                          (lambda (buffer start end _non-blocking? _breakable?)
                            (write-bytes buffer out start end)
                            (spend! (bytes-utf-8-length buffer #\? start end))
                            (stop-when-full)
                            (- end start))
                          void))
      (define ((part-writer write-part) part _port . mode)
        (apply write-part (copy part) out mode)
        (stop-when-full))
      (port-print-handler port (part-writer print))
      (port-write-handler port (part-writer write))
      (port-display-handler port (part-writer display))
      ((custom-write-accessor whole) whole port (if (print-as-expression) 0 #t)))
    (get-output-string out))

  (define start (copy v))
  (if cut? start v))

;; Under any other setting a long value can print short.
(define (printed-in-full?)
  (and (print-box) (print-hash-table) (print-struct) (not (print-vector-length))))

;; `format`, with a cost for each ~e that does not grow with its value.
(define (bounded-format message . args)
  (define print-value (error-value->string-handler))
  (define (print-excerpt v width)
    (print-value (if (printed-in-full?)
                     (excerpt v (* 4 width))
                     v)
                 width))
  (parameterize ([error-value->string-handler print-excerpt])
    (apply format message args)))

;; What ~s shows of v, cut like ~e.
(define (written v)
  (parameterize ([print-as-expression #f])
    (bounded-format "~e" v)))
