#lang racket/base

(require mlpack
         (only-in mlpack/tree/private/adaboost-classifier adaboost-classifier-result-tree)
         (only-in mlpack/tree/private/decision-tree-classifier decision-tree-classifier-result-tree)
         (only-in mlpack/tree/private/decision-tree-regressor decision-tree-regressor-result-tree)
         (only-in mlpack/tree/private/flat-tree flat-tree->hash)
         (only-in mlpack/tree/private/forest
                  extra-trees-classifier-result-tree
                  extra-trees-regressor-result-tree
                  random-forest-classifier-result-tree
                  random-forest-regressor-result-tree))

(provide ->data
         found->lists
         line
         (struct-out probe)
         probes
         six3
         three-rows)

;; observe gives a list of (name exact-or-close value): close for values computed
;; in floating point after loading, which another platform may round differently.
(struct probe (name fit observe))

(define line (list*->host-matrix '((0) (1) (2) (10) (11) (12))))
(define three-rows (list*->host-matrix '((0) (1) (2))))
(define six3 (list*->host-matrix '((1 2 0) (2 4 1) (3 5 0) (4 9 2) (5 9 1) (6 12 3))))
(define line-query (list*->host-matrix '((0.5) (11.5) (6))))
(define six3-query (list*->host-matrix '((1 3 1) (5 10 2) (0 0 0))))
;; Each row and query is at a different distance from every row, so that no
;; neighbours tie.
(define powers (list*->host-matrix '((0) (1) (3) (7) (15) (31))))
(define powers-query (list*->host-matrix '((4.5) (20) (-2))))
(define six-symbols (list->host-vector '(0 0 1 2 2 1)))
(define six3-classes '(a b a b b a))
(define six3-targets (list->host-vector '(1.0 2.0 3.0 5.0 8.0 13.0)))

(define (->data v)
  (cond
    [(host-matrix? v) (host-matrix->list* v)]
    [(host-vector? v) (host-vector->list v)]
    [(list? v) (map ->data v)]
    [else v]))

(define (found->lists found)
  (if (vector? found)
      (map host-vector->list (vector->list found))
      (->data found)))

(define ((stored . accessors) m)
  (for/list ([accessor (in-list accessors)])
    (list (object-name accessor) 'exact (->data (accessor m)))))

(define (computed mode proc . args)
  (list (object-name proc) mode (->data (apply proc args))))

(define (tree-entry tree)
  (list 'tree 'exact (flat-tree->hash tree)))

(define (search-entry search m X)
  (define-values (distances indices) (search m X))
  (list (object-name search) 'exact (list (found->lists distances) (found->lists indices))))

(define (neighbors-probe m)
  (append ((stored nearest-neighbors-result-n-samples-fit nearest-neighbors-result-n-features-in) m)
          (for*/list ([search (in-list (list nearest-neighbors-kneighbors
                                             nearest-neighbors-kfurthest
                                             nearest-neighbors-radius-neighbors))]
                      [X (in-list (list powers-query #f))])
            (search-entry search m X))))

(define ((neighbors-predictions mode predict) m)
  (for/list ([X (in-list (list powers-query #f))])
    (computed mode predict m X)))

(define (density-fit)
  (kernel-density-fit powers #:bandwidth 6.0 #:kernel 'epanechnikov #:rtol 0.05))

;; Log densities round differently with each libm, so they are compared with a fit
;; in this process rather than pinned.
(define (density-probe m)
  (define (densities fitted)
    (->data (kernel-density-score-samples fitted powers-query)))
  (append ((stored kernel-density-result-n-samples-fit
                   kernel-density-result-n-features-in
                   kernel-density-result-bandwidth)
           m)
          (list (list 'densities-as-fitted 'exact (equal? (densities m) (densities (density-fit)))))))

(define ((transforms transform inverse) m)
  (list (computed 'close transform m six3-query) (computed 'close inverse m six3-query)))

;; mlpack's features turn with the signs that LAPACK gives the singular vectors,
;; which differ between its builds. The features' products do not.
(define (nystroem-products m X)
  (define features (host-matrix->list* (nystroem-transform m X)))
  (for/list ([a (in-list features)])
    (for/list ([b (in-list features)])
      (for/sum ([x (in-list a)] [y (in-list b)]) (* x y)))))

(define ((hmm-probe accessors X) m)
  (append ((apply stored accessors) m)
          (list (computed 'exact hmm-predict m X)
                (computed 'close hmm-predict-proba m X)
                (computed 'close hmm-score m X))))

(define ((tree-probe tree-of
                     #:accessors accessors
                     #:predictions predictions
                     #:close-predictions [close-predictions '()])
         m)
  (cons (tree-entry (tree-of m))
        (append (for/list ([accessor (in-list accessors)])
                  (computed 'exact accessor m))
                (for/list ([predict (in-list predictions)])
                  (computed 'exact predict m six3-query))
                (for/list ([predict (in-list close-predictions)])
                  (computed 'close predict m six3-query)))))

(define probes
  (list
   (probe "kmeans-result"
          (lambda () (kmeans-fit six3 #:n-clusters 2))
          (lambda (m)
            (define centroids (kmeans-result-centroids m))
            (append ((stored kmeans-result-centroids
                             kmeans-result-labels
                             kmeans-result-inertia
                             kmeans-result-n-iter)
                     m)
                    (list (computed 'exact kmeans-predict centroids six3-query)
                          (computed 'close kmeans-score centroids six3-query)
                          (computed 'close kmeans-transform centroids six3-query)))))
   (probe "dbscan-result"
          (lambda () (dbscan-fit line #:eps 2 #:min-samples 2))
          (stored dbscan-result-labels dbscan-result-core-sample-indices))
   (probe
    "mean-shift-result"
    (lambda () (mean-shift-fit line #:bandwidth 4))
    (lambda (m)
      (append
       ((stored mean-shift-result-centroids mean-shift-result-labels mean-shift-result-n-iter) m)
       (list (computed 'exact mean-shift-predict (mean-shift-result-centroids m) line-query)))))
   (probe "single-linkage-result"
          (lambda () (single-linkage-fit line))
          (stored single-linkage-result-labels
                  single-linkage-result-children
                  single-linkage-result-distances))
   (probe
    "pca-result"
    (lambda () (pca-fit six3 #:n-components 2))
    (lambda (m)
      (append
       ((stored pca-result-components
                pca-result-explained-variance
                pca-result-explained-variance-ratio
                pca-result-singular-values
                pca-result-mean
                pca-result-noise-variance)
        m)
       (list (computed 'close pca-transform m six3-query)
             (computed 'close pca-inverse-transform m (list*->host-matrix '((1 -1) (0.5 2))))))))
   (probe
    "tsvd-result"
    (lambda () (tsvd-fit six3 #:n-components 2))
    (lambda (m)
      (append
       ((stored tsvd-result-components
                tsvd-result-explained-variance
                tsvd-result-explained-variance-ratio
                tsvd-result-singular-values)
        m)
       (list (computed 'close tsvd-transform m six3-query)
             (computed 'close tsvd-inverse-transform m (list*->host-matrix '((1 -1) (0.5 2))))))))
   (probe "nmf-result"
          (lambda () (nmf-fit six3 #:n-components 2))
          (lambda (m)
            (append
             ((stored nmf-result-components nmf-result-reconstruction-err nmf-result-n-iter) m)
             (list (computed 'close nmf-inverse-transform m (list*->host-matrix '((1 0) (0.5 2))))))))
   (probe "kernel-pca-result"
          (lambda () (kernel-pca-fit six3 #:n-components 2))
          (stored kernel-pca-result-eigenvalues kernel-pca-result-eigenvectors))
   (probe "nystroem-result"
          (lambda () (nystroem-fit six3 #:n-components 3))
          (lambda (m)
            (append ((stored nystroem-result-components
                             nystroem-result-kernel
                             nystroem-result-gamma
                             nystroem-result-degree
                             nystroem-result-coef0)
                     m)
                    (list (computed 'close nystroem-products m six3-query)))))
   (probe "radical-result"
          (lambda () (radical-fit six3 #:replicates 5))
          (lambda (m)
            (append ((stored radical-result-components radical-result-mixing radical-result-mean) m)
                    ((transforms radical-transform radical-inverse-transform) m))))
   (probe "standard-scaler-result"
          (lambda () (standard-scaler-fit six3))
          (lambda (m)
            (append ((stored standard-scaler-result-mean
                             standard-scaler-result-scale
                             standard-scaler-result-with-mean)
                     m)
                    ((transforms standard-scaler-transform standard-scaler-inverse-transform) m))))
   (probe "min-max-scaler-result"
          (lambda () (min-max-scaler-fit six3))
          (lambda (m)
            (append ((stored min-max-scaler-result-data-min
                             min-max-scaler-result-data-max
                             min-max-scaler-result-scale
                             min-max-scaler-result-min)
                     m)
                    ((transforms min-max-scaler-transform min-max-scaler-inverse-transform) m))))
   (probe "max-abs-scaler-result"
          (lambda () (max-abs-scaler-fit six3))
          (lambda (m)
            (append ((stored max-abs-scaler-result-scale) m)
                    ((transforms max-abs-scaler-transform max-abs-scaler-inverse-transform) m))))
   (probe "decision-tree-classifier-result"
          (lambda () (decision-tree-classifier-fit six3 six3-classes))
          (tree-probe decision-tree-classifier-result-tree
                      #:accessors (list decision-tree-classifier-result-n-features-in
                                        decision-tree-classifier-result-feature-importances
                                        decision-tree-classifier-result-classes
                                        decision-tree-classifier-result-depth
                                        decision-tree-classifier-result-n-leaves)
                      #:predictions (list decision-tree-classifier-predict
                                          decision-tree-classifier-predict-proba)))
   (probe "decision-tree-regressor-result"
          (lambda () (decision-tree-regressor-fit six3 six3-targets))
          (tree-probe decision-tree-regressor-result-tree
                      #:accessors (list decision-tree-regressor-result-n-features-in
                                        decision-tree-regressor-result-feature-importances
                                        decision-tree-regressor-result-depth
                                        decision-tree-regressor-result-n-leaves)
                      #:predictions (list decision-tree-regressor-predict)))
   (probe "random-forest-classifier-result"
          (lambda () (random-forest-classifier-fit six3 six3-classes #:n-estimators 2 #:max-depth 2))
          (tree-probe random-forest-classifier-result-tree
                      #:accessors (list random-forest-classifier-result-n-features-in
                                        random-forest-classifier-result-feature-importances
                                        random-forest-classifier-result-classes)
                      #:predictions (list random-forest-classifier-predict
                                          random-forest-classifier-predict-proba)))
   (probe "extra-trees-classifier-result"
          (lambda () (extra-trees-classifier-fit six3 six3-classes #:n-estimators 2 #:max-depth 2))
          (tree-probe extra-trees-classifier-result-tree
                      #:accessors (list extra-trees-classifier-result-n-features-in
                                        extra-trees-classifier-result-feature-importances
                                        extra-trees-classifier-result-classes)
                      #:predictions (list extra-trees-classifier-predict
                                          extra-trees-classifier-predict-proba)))
   (probe "random-forest-regressor-result"
          (lambda () (random-forest-regressor-fit six3 six3-targets #:n-estimators 2 #:max-depth 2))
          (tree-probe random-forest-regressor-result-tree
                      #:accessors (list random-forest-regressor-result-n-features-in
                                        random-forest-regressor-result-feature-importances)
                      #:predictions (list random-forest-regressor-predict)))
   (probe "extra-trees-regressor-result"
          (lambda () (extra-trees-regressor-fit six3 six3-targets #:n-estimators 2 #:max-depth 2))
          (tree-probe extra-trees-regressor-result-tree
                      #:accessors (list extra-trees-regressor-result-n-features-in
                                        extra-trees-regressor-result-feature-importances)
                      #:predictions (list extra-trees-regressor-predict)))
   (probe "adaboost-classifier-result"
          (lambda () (adaboost-classifier-fit six3 six3-classes #:n-estimators 3 #:max-depth 2))
          (tree-probe adaboost-classifier-result-tree
                      #:accessors (list adaboost-classifier-result-n-features-in
                                        adaboost-classifier-result-classes
                                        adaboost-classifier-result-estimator-weights)
                      #:predictions (list adaboost-classifier-predict)
                      #:close-predictions (list adaboost-classifier-predict-proba)))
   (probe "categorical-hmm-result"
          (lambda () (categorical-hmm-fit six-symbols #:n-components 2))
          (hmm-probe (list categorical-hmm-result-startprob
                           categorical-hmm-result-transmat
                           categorical-hmm-result-emissionprob
                           categorical-hmm-result-converged
                           categorical-hmm-result-n-iter
                           categorical-hmm-result-log-likelihood)
                     six-symbols))
   (probe "gaussian-hmm-result"
          (lambda () (gaussian-hmm-fit six3 #:n-components 2 #:covariance-type 'full #:reg-covar 1.0))
          (hmm-probe (list gaussian-hmm-result-startprob
                           gaussian-hmm-result-transmat
                           gaussian-hmm-result-means
                           gaussian-hmm-result-covariances
                           gaussian-hmm-result-converged
                           gaussian-hmm-result-n-iter
                           gaussian-hmm-result-log-likelihood)
                     six3-query))
   (probe "gaussian-mixture-result"
          (lambda () (gaussian-mixture-fit six3 #:n-components 2 #:reg-covar 1.0))
          (lambda (m)
            (append ((stored gaussian-mixture-result-weights
                             gaussian-mixture-result-means
                             gaussian-mixture-result-covariances
                             gaussian-mixture-result-converged
                             gaussian-mixture-result-n-iter
                             gaussian-mixture-result-lower-bound)
                     m)
                    (list (computed 'exact gaussian-mixture-predict m six3-query)
                          (computed 'close gaussian-mixture-predict-proba m six3-query)
                          (computed 'close gaussian-mixture-score-samples m six3-query)))))
   (probe "gmm-hmm-result"
          (lambda ()
            (gmm-hmm-fit six3 #:n-components 2 #:n-mix 2 #:covariance-type 'full #:reg-covar 1.0))
          (hmm-probe (list gmm-hmm-result-startprob
                           gmm-hmm-result-transmat
                           gmm-hmm-result-weights
                           gmm-hmm-result-means
                           gmm-hmm-result-covariances
                           gmm-hmm-result-converged
                           gmm-hmm-result-n-iter
                           gmm-hmm-result-log-likelihood)
                     six3-query))
   (probe "gaussian-nb-result"
          (lambda () (gaussian-nb-fit six3 six3-classes))
          (lambda (m)
            (append ((stored gaussian-nb-result-classes
                             gaussian-nb-result-class-count
                             gaussian-nb-result-class-prior
                             gaussian-nb-result-theta
                             gaussian-nb-result-var
                             gaussian-nb-result-epsilon
                             gaussian-nb-result-n-features-in)
                     m)
                    (list (computed 'exact gaussian-nb-predict m six3-query)
                          (computed 'close gaussian-nb-predict-proba m six3-query)))))
   (probe "nearest-neighbors-result"
          (lambda () (nearest-neighbors-fit powers #:n-neighbors 2 #:radius 4.0 #:metric 'manhattan))
          neighbors-probe)
   (probe "kneighbors-classifier-result"
          (lambda ()
            (kneighbors-classifier-fit powers six3-classes #:n-neighbors 3 #:weights 'distance))
          (lambda (m)
            (append ((stored kneighbors-classifier-result-classes
                             kneighbors-classifier-result-n-samples-fit
                             kneighbors-classifier-result-n-features-in)
                     m)
                    ((neighbors-predictions 'exact kneighbors-classifier-predict) m)
                    ((neighbors-predictions 'close kneighbors-classifier-predict-proba) m))))
   (probe "kneighbors-regressor-result"
          (lambda ()
            (kneighbors-regressor-fit powers six3-targets #:n-neighbors 2 #:metric 'chebyshev))
          (lambda (m)
            (append ((stored kneighbors-regressor-result-n-samples-fit
                             kneighbors-regressor-result-n-features-in)
                     m)
                    ((neighbors-predictions 'close kneighbors-regressor-predict) m))))
   (probe "kernel-density-result" density-fit density-probe)))
