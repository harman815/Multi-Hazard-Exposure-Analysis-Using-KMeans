"""
Dimensionality Reduction Module: PCA and t-SNE for Retinal Feature Embeddings.
Computes low-dimensional embeddings (2D & 3D), explained variance, loadings,
and out-of-sample query projection for real-time explainable screening.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

class DRDimensionalityReducer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca_2d = None
        self.pca_3d = None
        self.pca_full = None
        self.tsne_2d = None
        self.tsne_3d = None
        self.X_scaled = None
        self.X_raw = None
        self.y_labels = None
        self.feature_names = None
        self.pca_2d_coords = None
        self.pca_3d_coords = None
        self.tsne_2d_coords = None
        self.tsne_3d_coords = None
        self.nn_model_raw = None
        self.nn_model_pca = None
        self.nn_model_tsne = None

    def fit_transform(self, X: np.ndarray, y: np.ndarray, feature_names: list, tsne_perplexity: float = 30.0):
        """
        Fit PCA and t-SNE on high-dimensional retinal feature matrix.
        X shape: (N, D), y shape: (N,)
        """
        self.X_raw = np.array(X, dtype=np.float32)
        self.y_labels = np.array(y, dtype=np.int32)
        self.feature_names = feature_names

        # 1. Standardize features to zero mean and unit variance
        self.X_scaled = self.scaler.fit_transform(self.X_raw)

        # 2. PCA Full for explained variance and scree plot
        self.pca_full = PCA(random_state=self.random_state)
        self.pca_full.fit(self.X_scaled)

        # 2D and 3D PCA projections
        self.pca_2d = PCA(n_components=2, random_state=self.random_state)
        self.pca_2d_coords = self.pca_2d.fit_transform(self.X_scaled)

        self.pca_3d = PCA(n_components=3, random_state=self.random_state)
        self.pca_3d_coords = self.pca_3d.fit_transform(self.X_scaled)

        # 3. t-SNE 2D and 3D embeddings
        # Ensure perplexity is valid for dataset size
        n_samples = len(X)
        safe_perplexity = min(max(5.0, tsne_perplexity), max(5.0, (n_samples - 1) / 3.0))

        self.tsne_2d = TSNE(
            n_components=2,
            perplexity=safe_perplexity,
            learning_rate="auto",
            init="pca",
            max_iter=1000,
            random_state=self.random_state
        )
        self.tsne_2d_coords = self.tsne_2d.fit_transform(self.X_scaled)

        self.tsne_3d = TSNE(
            n_components=3,
            perplexity=safe_perplexity,
            learning_rate="auto",
            init="pca",
            max_iter=1000,
            random_state=self.random_state
        )
        self.tsne_3d_coords = self.tsne_3d.fit_transform(self.X_scaled)

        # 4. Nearest Neighbor indexers for out-of-sample query projection and k-NN verification
        self.nn_model_raw = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(self.X_scaled)
        self.nn_model_pca = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(self.pca_2d_coords)
        self.nn_model_tsne = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(self.tsne_2d_coords)

        return self.get_summary()

    def recompute_tsne(self, perplexity: float = 30.0, learning_rate: str = "auto", n_iter: int = 1000):
        """
        Dynamically recompute t-SNE projection with user-tuned hyperparameters.
        """
        n_samples = len(self.X_scaled)
        safe_perplexity = min(max(5.0, perplexity), max(5.0, (n_samples - 1) / 3.0))

        tsne_new = TSNE(
            n_components=2,
            perplexity=safe_perplexity,
            learning_rate=learning_rate,
            init="pca",
            max_iter=n_iter,
            random_state=self.random_state
        )
        self.tsne_2d_coords = tsne_new.fit_transform(self.X_scaled)
        self.nn_model_tsne = NearestNeighbors(n_neighbors=5, metric="euclidean").fit(self.tsne_2d_coords)

        return {
            "tsne_2d": self.tsne_2d_coords.tolist(),
            "kl_divergence": float(tsne_new.kl_divergence_),
            "perplexity_used": float(safe_perplexity)
        }

    def project_query(self, query_features: list) -> dict:
        """
        Project an unseen test/uploaded retinal feature vector into the PCA and t-SNE spaces.
        Uses exact linear transformation for PCA and k-NN local manifold interpolation for t-SNE.
        """
        q_raw = np.array(query_features, dtype=np.float32).reshape(1, -1)
        q_scaled = self.scaler.transform(q_raw)

        # Exact PCA projection
        pca_2d_point = self.pca_2d.transform(q_scaled)[0].tolist()
        pca_3d_point = self.pca_3d.transform(q_scaled)[0].tolist()

        # t-SNE projection via k-NN Kernel Manifold Interpolation
        # Since t-SNE is non-parametric, a new sample is placed according to its
        # high-D nearest neighbors' t-SNE coordinates, weighted by softmax affinity:
        distances, indices = self.nn_model_raw.kneighbors(q_scaled, n_neighbors=5)
        dists = distances[0]
        inds = indices[0]

        # Softmax weights over Euclidean distance in scaled high-D space
        sigma = np.std(dists) + 1e-4
        weights = np.exp(-dists / sigma)
        weights /= np.sum(weights)

        tsne_2d_point = np.sum(self.tsne_2d_coords[inds] * weights[:, np.newaxis], axis=0).tolist()
        tsne_3d_point = np.sum(self.tsne_3d_coords[inds] * weights[:, np.newaxis], axis=0).tolist()

        # Nearest neighbor diagnosis prediction
        neighbor_grades = [int(self.y_labels[idx]) for idx in inds]
        predicted_grade = int(max(set(neighbor_grades), key=neighbor_grades.count))

        # Grade confidence distribution
        grade_counts = {g: 0.0 for g in range(5)}
        for g, w in zip(neighbor_grades, weights):
            grade_counts[g] += float(w)

        return {
            "pca_2d": pca_2d_point,
            "pca_3d": pca_3d_point,
            "tsne_2d": tsne_2d_point,
            "tsne_3d": tsne_3d_point,
            "predicted_grade": predicted_grade,
            "neighbor_indices": [int(i) for i in inds],
            "neighbor_grades": neighbor_grades,
            "confidence_scores": grade_counts
        }

    def get_pca_loadings(self, top_k: int = 10) -> dict:
        """
        Extract PCA component loadings to explain which retinal biomarkers
        dominate PC1 (Primary Severity Axis) and PC2 (Morphological Heterogeneity).
        """
        components = self.pca_full.components_  # shape: (n_components, n_features)
        evr = self.pca_full.explained_variance_ratio_

        loadings = []
        for i in range(min(5, len(components))):
            comp_loadings = components[i]
            # Pair with feature names
            pairs = list(zip(self.feature_names, comp_loadings))
            # Sort by absolute loading magnitude
            pairs.sort(key=lambda x: abs(x[1]), reverse=True)
            loadings.append({
                "component": f"PC{i+1}",
                "explained_variance_ratio": float(evr[i]),
                "top_features": [{"name": name, "loading": float(val), "abs_loading": float(abs(val))} for name, val in pairs[:top_k]]
            })

        return {
            "loadings": loadings,
            "explained_variance_ratio": [float(v) for v in evr[:15]],
            "cumulative_variance": [float(v) for v in np.cumsum(evr[:15])]
        }

    def get_summary(self) -> dict:
        """Return full coordinates, explained variance, and scree data."""
        return {
            "pca_2d": self.pca_2d_coords.tolist(),
            "pca_3d": self.pca_3d_coords.tolist(),
            "tsne_2d": self.tsne_2d_coords.tolist(),
            "tsne_3d": self.tsne_3d_coords.tolist(),
            "pca_evr": [float(v) for v in self.pca_full.explained_variance_ratio_[:10]],
            "pca_cumulative_evr": [float(v) for v in np.cumsum(self.pca_full.explained_variance_ratio_[:10])]
        }
