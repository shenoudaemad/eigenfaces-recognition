"""PCA from scratch via eigendecomposition of the covariance matrix."""
import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # covariance in the small dimension when N << D (gram trick)
        n = len(Xc)
        gram = Xc @ Xc.T / n
        vals, vecs = np.linalg.eigh(gram)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        comps = (Xc.T @ vecs).T
        comps /= np.linalg.norm(comps, axis=1, keepdims=True) + 1e-12
        self.components_ = comps[:self.n_components]
        self.explained_variance_ratio_ = vals[:self.n_components] / vals.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_
