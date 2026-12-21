#lang racket/base

(require (only-in mlpack/core/private/define-who define/who))

(provide bytes->model
         load-model
         model->bytes
         save-model)

(define (unimplemented who)
  (error who "unimplemented"))

(define/who (model->bytes who _model) (unimplemented who))

(define/who (bytes->model who _bytes) (unimplemented who))

(define/who (save-model who _model _path) (unimplemented who))

(define/who (load-model who _path) (unimplemented who))
