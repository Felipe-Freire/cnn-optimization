"""Statistical Signal Processing (PES) analyses of the Ringer rings.

Analyses of the rings and of the quantized CNN1D of the optimization project. The optimization outputs
are read only through ``src.pes.artifacts``, and the results are written to their own export tree
(``results/<prefix>/PES_Ringer/...``).

Modules:
    sp           SP index, ROC knee, working-point thresholds and fixed-threshold evaluation.
    data         Loading of the 100 raw rings, v0/v2 views and the split of notebook 01.
    artifacts    Read-only access to the optimization outputs (allocation, paired CV, costs).
    descriptive  Moments, Gamma/Beta fits, correlation and per-ring discrimination.
    covariance   Class/pooled covariance, Tikhonov regularization and conditioning.
    detection    Fisher, QDA and logistic detectors, Mahalanobis distance and Gaussian detection theory.
    reduction    PCA and Principal Components of Discrimination (PCD).
    benchmark    Holdout evaluation of the detectors with the protocol of notebook 01.
    predictions  Per-event scores of the CNN1D models, reproduced fold by fold (TensorFlow).
    uncertainty  CRLB, delta method, Beta posteriors and bootstrap of P_D, P_FA and SP.
    hypothesis   McNemar, Holm, paired-difference intervals and equivalence tests.
    plots        Figures of the PES analyses.

Except for ``predictions`` (and ``data``, which slices the rings with ``src.metrics``), the modules depend
only on numpy, scipy, pandas, scikit-learn and matplotlib.
"""
