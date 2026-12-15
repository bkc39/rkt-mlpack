#lang racket/base

(require (only-in racket/format ~a)
         (only-in racket/list range)
         (only-in racket/match match)
         (only-in racket/string string-join string-replace))

(provide array-text)

(define threshold 1000)
(define axis-threshold 20)
(define edge-items 3)

(define (axis-indices n shape)
  (if (and (> n (* 2 edge-items)) (or (> n axis-threshold) (> (apply * shape) threshold)))
      (append (range edge-items) '(...) (range (- n edge-items) n))
      (range n)))

(define (cells-text cells width)
  (string-join (for/list ([cell (in-list cells)])
                 (if (eq? cell '...)
                     "..."
                     (~a cell #:min-width width #:align 'right)))
               " "
               #:before-first "["
               #:after-last "]"))

(define (widest rows)
  (for*/fold ([width 0])
             ([row (in-list rows)]
              [cell (in-list row)]
              #:unless (eq? cell '...))
    (max width (string-length cell))))

(define (values-text shape ref)
  (define (cell . indices)
    (if (memq '... indices)
        '...
        (number->string (apply ref indices))))
  (match shape
    [(list n)
     (define cells (map cell (axis-indices n shape)))
     (cells-text cells (widest (list cells)))]
    [(list rows cols)
     (define col-indices (axis-indices cols shape))
     (define grid
       (for/list ([i (in-list (axis-indices rows shape))])
         (if (eq? i '...)
             '...
             (for/list ([j (in-list col-indices)])
               (cell i j)))))
     (define width (widest (filter list? grid)))
     (string-join (for/list ([row (in-list grid)])
                    (if (eq? row '...)
                        "..."
                        (cells-text row width)))
                  "\n "
                  #:before-first "["
                  #:after-last "]")]))

(define (array-text kind dtype shape ref)
  (define text (values-text shape ref))
  (define header
    (format "~a ~a~a"
            kind
            dtype
            (string-join (map number->string shape) "×" #:before-first "[" #:after-last "]")))
  (if (regexp-match? #rx"\n" text)
      (format "#<~a\n ~a>" header (string-replace text "\n" "\n "))
      (format "#<~a ~a>" header text)))
