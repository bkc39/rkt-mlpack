#lang racket/base

(require "naive-bayes/private/gaussian-nb.rkt")

(provide (except-out (all-from-out "naive-bayes/private/gaussian-nb.rkt")
                     gaussian-nb-result-priors
                     gaussian-nb-result-raw-var
                     gaussian-nb-result-theta-low
                     gaussian-nb-result-var-smoothing))
