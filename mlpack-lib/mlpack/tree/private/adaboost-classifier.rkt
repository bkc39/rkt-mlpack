#lang racket/base

(require (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters))

(provide adaboost-classifier-fit
         adaboost-classifier-params
         adaboost-classifier-predict
         adaboost-classifier-predict-proba
         adaboost-classifier-result-classes
         adaboost-classifier-result-estimator-weights
         adaboost-classifier-result-n-features-in
         adaboost-classifier-result?)

(struct adaboost-classifier-result (model labels cols weights))

(define-hyperparameters adaboost-classifier-params
  [n-estimators 50]
  [criterion 'gini]
  [max-depth 1]
  [min-samples-leaf 1]
  [random-state 0])

(define/who (adaboost-classifier-fit who X y #:hyperparameters adaboost-classifier-params)
  (error 'unimplemented))

(define/who (adaboost-classifier-result-classes who result) (error 'unimplemented))

(define/who (adaboost-classifier-result-n-features-in who result) (error 'unimplemented))

(define/who (adaboost-classifier-result-estimator-weights who result) (error 'unimplemented))

(define/who (adaboost-classifier-predict-proba who result X) (error 'unimplemented))

(define/who (adaboost-classifier-predict who result X) (error 'unimplemented))
