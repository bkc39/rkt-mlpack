#lang racket/base

(provide boolean-codec
         (struct-out codec)
         count-codec
         (struct-out cursor)
         cursor-rest
         cursor-take!
         float64-matrix-codec
         float64-vector-codec
         flonum-codec
         int64-matrix-codec
         int64-vector-codec
         integer-codec
         list-of-codec
         none-codec
         or-false-codec
         pair-of-codec
         raise-invalid
         real-codec
         string-codec
         symbol-codec
         vector-of-codec)

(struct codec (expected least check write read))

(struct cursor (bytes [position #:mutable]))

(define (unimplemented . _)
  (error 'saved "unimplemented"))

(define cursor-take! unimplemented)
(define cursor-rest unimplemented)
(define raise-invalid unimplemented)

(define (stub)
  (codec "" 0 unimplemented unimplemented unimplemented))

(define boolean-codec (stub))
(define count-codec (stub))
(define flonum-codec (stub))
(define integer-codec (stub))
(define real-codec (stub))
(define string-codec (stub))
(define symbol-codec (stub))
(define none-codec (stub))
(define float64-vector-codec (stub))
(define int64-vector-codec (stub))
(define float64-matrix-codec (stub))
(define int64-matrix-codec (stub))
(define (or-false-codec _)
  (stub))
(define (vector-of-codec _)
  (stub))
(define (list-of-codec _)
  (stub))
(define (pair-of-codec _a _b)
  (stub))
