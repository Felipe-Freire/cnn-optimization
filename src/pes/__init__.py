"""Statistical Signal Processing (PES) analyses of the Ringer rings.

Extension of the optimization project, kept decoupled from it: these modules only add new
files, read the optimization outputs through ``src.pes.artifacts`` and write to their own export
tree (``results/<prefix>/PES_Ringer/...``).

Modules:
    sp           SP index, ROC knee and fixed-threshold evaluation (numpy only).
    data         Loading of the 100 raw rings, v0/v2 views and the split of notebook 01.
    artifacts    Read-only access to the optimization outputs (allocation, paired CV).
    descriptive  Moments, Gamma/Beta fits, correlation and per-ring discrimination.
    covariance   Class/pooled covariance, Tikhonov regularization and conditioning.
    detection    Fisher discriminant and Mahalanobis distance.
    reduction    PCA and Principal Components of Discrimination (PCD).
    plots        Figures of the PES analyses.

The statistical modules depend only on numpy, scipy, pandas and scikit-learn.
"""
