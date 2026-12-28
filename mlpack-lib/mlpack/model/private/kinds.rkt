#lang racket/base

(require (only-in (submod mlpack/cluster/private/dbscan model) dbscan-kind)
         (only-in (submod mlpack/cluster/private/kmeans model) kmeans-kind)
         (only-in (submod mlpack/cluster/private/mean-shift model) mean-shift-kind)
         (only-in (submod mlpack/cluster/private/single-linkage model) single-linkage-kind)
         (only-in (submod mlpack/decomposition/private/kernel-pca model) kernel-pca-kind)
         (only-in (submod mlpack/decomposition/private/nmf model) nmf-kind)
         (only-in (submod mlpack/decomposition/private/nystroem model) nystroem-kind)
         (only-in (submod mlpack/decomposition/private/pca model) pca-kind)
         (only-in (submod mlpack/decomposition/private/radical model) radical-kind)
         (only-in (submod mlpack/decomposition/private/tsvd model) tsvd-kind)
         (only-in (submod mlpack/density/private/kernel-density model) kernel-density-kind)
         (only-in (submod mlpack/mixture/private/categorical-hmm model) categorical-hmm-kind)
         (only-in (submod mlpack/mixture/private/gaussian-hmm model) gaussian-hmm-kind)
         (only-in (submod mlpack/mixture/private/gmm-hmm model) gmm-hmm-kind)
         (only-in (submod mlpack/mixture/private/gaussian-mixture model) gaussian-mixture-kind)
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model) gaussian-nb-kind)
         (only-in (submod mlpack/neighbors/private/kneighbors-classifier model)
                  kneighbors-classifier-kind)
         (only-in (submod mlpack/neighbors/private/kneighbors-regressor model)
                  kneighbors-regressor-kind)
         (only-in (submod mlpack/neighbors/private/nearest-neighbors model) nearest-neighbors-kind)
         (only-in (submod mlpack/preprocessing/private/max-abs-scaler model) max-abs-scaler-kind)
         (only-in (submod mlpack/preprocessing/private/min-max-scaler model) min-max-scaler-kind)
         (only-in (submod mlpack/preprocessing/private/standard-scaler model) standard-scaler-kind)
         (only-in (submod mlpack/tree/private/adaboost-classifier model) adaboost-classifier-kind)
         (only-in (submod mlpack/tree/private/decision-tree-classifier model)
                  decision-tree-classifier-kind)
         (only-in (submod mlpack/tree/private/decision-tree-regressor model)
                  decision-tree-regressor-kind)
         (only-in (submod mlpack/tree/private/forest model)
                  extra-trees-classifier-kind
                  extra-trees-regressor-kind
                  random-forest-classifier-kind
                  random-forest-regressor-kind))

(provide kinds)

(define kinds
  (list kmeans-kind
        dbscan-kind
        mean-shift-kind
        single-linkage-kind
        pca-kind
        tsvd-kind
        nmf-kind
        kernel-pca-kind
        nystroem-kind
        radical-kind
        standard-scaler-kind
        min-max-scaler-kind
        max-abs-scaler-kind
        decision-tree-classifier-kind
        decision-tree-regressor-kind
        random-forest-classifier-kind
        extra-trees-classifier-kind
        random-forest-regressor-kind
        extra-trees-regressor-kind
        adaboost-classifier-kind
        categorical-hmm-kind
        gaussian-hmm-kind
        gmm-hmm-kind
        gaussian-mixture-kind
        gaussian-nb-kind
        nearest-neighbors-kind
        kneighbors-classifier-kind
        kneighbors-regressor-kind
        kernel-density-kind))
