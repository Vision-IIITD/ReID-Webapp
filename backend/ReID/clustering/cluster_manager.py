"""
- Initial DBSCAN clustering using Jaccard distance
- Constrained clustering refinement with user feedback
- Medoid computation using cosine distance in feature space
- Distance matrix and feature storage
"""

import numpy as np
import os
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from Common.shared_utils import logger, REID_UPLOAD_DIR
# from .constrained_clustering import constrained_dbscan
from .constrained_clustering import constrained_clustering
from .faiss_rerank import compute_jaccard_distance

# Encoding for the appended flank dimension. On L2-normalised features this
# splits the squared-distance range [0,4] exactly at 2, so every same-flank pair
# ends up closer than every cross-flank pair, while ranking *within* a flank is
# preserved (the map is linear in cosine). Anything not in this map - NULL,
# unknown, non-tiger species - encodes as 0.0, which is neutral.
FLANK_ENCODING = {"left": 1.0, "right": -1.0}

# A refined cluster inherits the previous round's number if it shares at least this much of its
# membership (Jaccard) with that cluster; one shared image could mean anything. A cluster that
# contains the whole previous cluster inherits regardless (stabilise_labels). Fresh numbers are
# above every number the session has stored, so the results endpoints sort by number.
STABLE_ID_MIN_JACCARD = 0.2

# Outlier suggestions written per cluster by store_clustering_results. 0 since 2026-11-13: outliers
# are no longer suggested under clusters (a replacement mechanism is planned). The readers of the
# stored suggestion rows stay, because earlier iterations still hold them. Set to 5 to restore.
OUTLIER_SUGGESTIONS_PER_CLUSTER = 0

# DEBUG: Custom debug output
DEBUG_FILE = "/aim-wc-webapp/temp_dev_storage/debugging_webapp/2611.txt"
def debug_log(msg, pre_msg=None):
    with open(DEBUG_FILE, "a") as f:
        f.write(f"********** cluster_manager.py **********\n")
        if pre_msg:
            f.write(f">>> {pre_msg} <<<\n")
        f.write(f"{msg}\n")
        f.write(f"****************************************\n\n")


class ClusteringManager:
    """
    Manages clustering operations for a ReID session
    """

    def __init__(self, session_id, db_connection):
        """
        Initialize the clustering manager

        Args:
            session_id: Unique identifier for the ReID session
            db_connection: Active database connection
        """
        self.session_id = session_id
        self.conn = db_connection
        self.jaccard_distance_matrix = None
        self.features = None

    def initial_clustering(self, features, eps=0.3, min_samples=4, k1=20, k2=6, flanks=None):
        """
        Perform initial DBSCAN clustering using Jaccard distance from k-reciprocal neighbors

        Args:
            features: numpy array of shape (n_samples, feature_dim)
            eps: DBSCAN epsilon parameter (default: 0.6)
            min_samples: DBSCAN min_samples parameter (default: 4)
            k1: k1 parameter for k-reciprocal neighbors (default: 20)
            k2: k2 parameter for k-reciprocal neighbors (default: 6)
            flanks: optional list of per-sample flank labels ('left'/'right'/None),
                    in the same order as features. See FLANK_ENCODING.

        Returns:
            labels: Cluster labels for each sample (-1 for outliers)
            jaccard_distance_matrix: Jaccard distance matrix used for clustering
        """
        logger.info(f"Starting initial clustering for session {self.session_id}")
        logger.info(f"Features shape: {features.shape}, eps={eps}, min_samples={min_samples}")

        # features being stored for medoid computation (1**)
        self.features = features
        self._store_features(features)

        # jaccard distance matrix using k-reciprocal neighbors
        logger.info("Computing Jaccard distance matrix (k-reciprocal neighbors)...")
        logger.info(f"Using k1={k1}, k2={k2}")

        # Convert numpy array to torch tensor for compute_jaccard_distance (expects torch tensors)
        features_tensor = torch.from_numpy(features).float()
        if torch.cuda.is_available():
            features_tensor = features_tensor.cuda()
            logger.info("Using CUDA for Jaccard distance computation")
        else:
            logger.info("Using CPU for Jaccard distance computation")
        
        ## normalising the original unnormalised features as faiss_rerank requires those

        features_tensor = torch.nn.functional.normalize(features_tensor, p=2, dim=1)

        # Append the flank dimension (must come AFTER normalisation - on raw
        # features a +-1 would be swamped by a dot product of ~4489).
        if flanks is not None:
            if len(flanks) != features_tensor.shape[0]:
                raise ValueError(
                    f"flanks length {len(flanks)} does not match feature count "
                    f"{features_tensor.shape[0]} - ordering contract broken"
                )
            flank_values = [FLANK_ENCODING.get(f, 0.0) for f in flanks]
            n_encoded = sum(1 for v in flank_values if v != 0.0)

            if n_encoded == 0:
                # An all-zero column renormalises back to the input, so this is
                # a no-op; skipped for clarity rather than correctness.
                logger.info("No flank labels present - skipping flank dimension")
            else:
                flank_col = torch.tensor(flank_values, dtype=torch.float32,
                                         device=features_tensor.device).view(-1, 1)
                features_tensor = torch.cat([features_tensor, flank_col], dim=1)
                features_tensor = torch.nn.functional.normalize(features_tensor, p=2, dim=1)
                logger.info(
                    f"Appended flank dimension: {n_encoded}/{len(flank_values)} crops encoded, "
                    f"feature dim now {features_tensor.shape[1]}"
                )

        jaccard_distance_matrix = compute_jaccard_distance(
            features_tensor,
            k1=k1,
            k2=k2,
            search_option=3,  # 2: GPU, 3: CPU
            use_float16=False
        )

        self.jaccard_distance_matrix = jaccard_distance_matrix
        logger.info(f"Jaccard distance matrix computed, shape: {jaccard_distance_matrix.shape}")

        # Store Jaccard distance matrix 
        self._store_distance_matrix(jaccard_distance_matrix)

        logger.info("Running DBSCAN clustering on Jaccard distance matrix...")
        dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
        labels = dbscan.fit_predict(jaccard_distance_matrix) 
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_outliers = list(labels).count(-1)
        logger.info(f"Initial clustering complete: {n_clusters} clusters, {n_outliers} outliers")

        return labels, jaccard_distance_matrix

    def refine_clustering(self, ml_pairs, cl_pairs, eps=0.6, min_samples=4):
        """
        Refine clustering using constrained DBSCAN with user feedback

        IMPORTANT: Does NOT re-run DBSCAN. Starts from previous iteration's labels
        and applies constraints

        Args:
            ml_pairs: List of must-link pairs (tuples of image indices)
            cl_pairs: List of cannot-link pairs (tuples of image indices)
            eps: DBSCAN epsilon parameter (default: 0.6, unused in refinement)
            min_samples: DBSCAN min_samples parameter for singleton filtering (default: 4)

        Returns:
            refined_labels: New cluster assignments after constraint enforcement
        """
        logger.info(f"Refining clustering for session {self.session_id}")
        logger.info(f"Constraints: {len(ml_pairs)} must-link, {len(cl_pairs)} cannot-link")

        if self.jaccard_distance_matrix is None:
            self.jaccard_distance_matrix = self._load_distance_matrix()

        if self.jaccard_distance_matrix is None:
            logger.error("Jaccard distance matrix not found - cannot refine clustering")
            raise ValueError("Jaccard distance matrix not available for refinement")

        # ============ Load labels from PREVIOUS iteration  ============
        logger.info("Loading labels from previous iteration...")
        previous_labels = self._load_previous_labels()

        if previous_labels is None:
            logger.error("No previous labels found - cannot refine")
            raise ValueError("Previous iteration labels not found")
        # else: 
        #     debug_log(previous_labels, "previous labels")

        logger.info(f"Loaded {len(previous_labels)} labels from previous iteration")

        # Log previous clustering state
        unique_prev, counts_prev = np.unique(previous_labels, return_counts=True)
        previous_clustering = dict(zip(unique_prev, counts_prev))
        logger.info(f"Previous clustering: {previous_clustering}")

        # debug_log(previous_clustering, "Previous Clustering")
        # ===================================================================================

        # Convert pairs to numpy arrays
        ml_array = np.array(ml_pairs) if len(ml_pairs) > 0 else np.array([]).reshape(0, 2)
        cl_array = np.array(cl_pairs) if len(cl_pairs) > 0 else np.array([]).reshape(0, 2)

        # debug_log(ml_array, "must link array containing indices")
        # debug_log(cl_array, "cannot link array containing indices")

        # Log CL pairs with their current cluster assignments (with the help of previous labels fetched, and the ml and cl pair arrays)
        if len(cl_pairs) > 0:
            logger.info("CL pair details:")
            for idx_a, idx_b in cl_pairs:
                label_a = previous_labels[idx_a] if idx_a < len(previous_labels) else "OUT_OF_BOUNDS"
                label_b = previous_labels[idx_b] if idx_b < len(previous_labels) else "OUT_OF_BOUNDS"
                logger.info(f"  CL({idx_a}, {idx_b}): labels=({label_a}, {label_b})")
                if label_a == label_b and label_a != -1:
                    logger.info(f"    ********************️  Both in same cluster {label_a} - should be split! ***************************")
                elif label_a == -1 or label_b == -1:
                    logger.warning(f"    *****************  One or both are outliers ***************************")
                    # debug_log(label_a, "one of the images are outliers (present in cl pair array)")

        # ============ Generate pseudo-labels for outliers  ============
        num_clusters = previous_labels.max() + 1 if len(previous_labels[previous_labels >= 0]) > 0 else 0
        outlier_mask = previous_labels == -1
        num_outliers = np.sum(outlier_mask)

        # debug_log(num_clusters, "total clusters")
        # debug_log(num_outliers, "total outliers")

        pseudo_labels = previous_labels.copy()
        if num_outliers > 0:
            logger.info(f"Assigning pseudo-labels to {num_outliers} outliers")
            outlier_indices = np.where(outlier_mask)[0]
            for i, outlier_idx in enumerate(outlier_indices):
                pseudo_labels[outlier_idx] = num_clusters + i

        logger.info(f"Pseudo-labels generated: {len(set(pseudo_labels))} unique labels")

        # =======================================================================================

        # ============ Apply constrained clustering  ============
        logger.info(f"Applying constraints without running dbscan ")
        try:
            # Convert to list of tuples (not list of lists) - sets require hashable types
            ml_pairs_list = [tuple(pair) for pair in ml_array] if len(ml_array) > 0 else []
            cl_pairs_list = [tuple(pair) for pair in cl_array] if len(cl_array) > 0 else []

            refined_labels = constrained_clustering(
                labels=pseudo_labels,  # using pseudo_labels 
                rerank_dist=self.jaccard_distance_matrix,
                method="~DBSCAN",  
                min_samples=min_samples,
                ml_pairs=ml_pairs_list,
                cl_pairs=cl_pairs_list,
                sanity_check=True
            )
            # Log what constrained_clustering did
            unique_refined, counts_refined = np.unique(refined_labels, return_counts=True)
            logger.info(f"After constrained_clustering: {dict(zip(unique_refined, counts_refined))}")

            # Check if CL pairs were separated
            if len(cl_pairs) > 0:
                logger.info("Checking CL pair separations:")
                for idx_a, idx_b in cl_pairs:
                    label_a = refined_labels[idx_a]
                    label_b = refined_labels[idx_b]
                    logger.info(f"  CL({idx_a}, {idx_b}): labels=({label_a}, {label_b})")
                    if label_a == label_b and label_a != -1 and label_b != -1: ############# added check for label_b = -1
                        logger.error(f"    ********** STILL in same cluster {label_a} - constraint NOT enforced!")
                    elif label_a != label_b and label_a != -1 and label_b != -1:
                        logger.info("Completely Seperated, and none is an outlier")
                    else:
                        logger.info(f"   ********** Separated (or one is outlier)")

        except Exception as e:
            logger.error(f"Constrained clustering failed: {e}", exc_info=True)
            logger.info("Falling back to previous iteration labels")
            refined_labels = previous_labels
        # ================================================================================

        # ============ Filter singletons after constraint enforcement ============
        unique, counts = np.unique(refined_labels, return_counts=True)
        singleton_labels = unique[counts < min_samples]
        mask = np.isin(refined_labels, singleton_labels)
        num_filtered = np.sum(mask)
        refined_labels[mask] = -1

        if num_filtered > 0:
            logger.info(f"Filtered {num_filtered} singleton points to outliers after refinement")
        # =========================================================================

        n_clusters = len(set(refined_labels)) - (1 if -1 in refined_labels else 0)
        n_outliers = list(refined_labels).count(-1)
        logger.info(f"Refined clustering complete: {n_clusters} clusters, {n_outliers} outliers")

        return refined_labels

    def stabilise_labels(self, previous_labels, new_labels):
        """
        Give a refined clustering the previous iteration's cluster numbers.

        Both arrays are positional over the same ORDER BY ui.id list. Old and new clusters are
        matched one-to-one (Hungarian on the Jaccard overlap of their members); a matched new
        cluster takes the old number, an unmatched one gets a fresh number above every number the
        session has ever stored, so a retired number never comes back.
        A match counts at Jaccard >= STABLE_ID_MIN_JACCARD, or when the old cluster lies entirely
        inside the new one. Outliers (-1) are untouched.
        constrained_clustering renumbers its output 0..m-1, so this runs after refine_clustering
        and before compute_medoids (whose dict is keyed by label).
        """
        previous_labels = np.asarray(previous_labels)
        new_labels = np.asarray(new_labels)
        if previous_labels.shape != new_labels.shape:
            raise ValueError(
                f"stabilise_labels: previous labels {previous_labels.shape} vs new labels "
                f"{new_labels.shape} - ordering contract broken"
            )

        old_ids = [int(c) for c in np.unique(previous_labels) if c != -1]
        new_ids = [int(c) for c in np.unique(new_labels) if c != -1]
        old_members = {c: set(np.where(previous_labels == c)[0]) for c in old_ids}
        new_members = {c: set(np.where(new_labels == c)[0]) for c in new_ids}

        inherited = {}   # new label -> (old number, jaccard)
        if old_ids and new_ids:
            jaccard = np.zeros((len(new_ids), len(old_ids)))
            for i, n in enumerate(new_ids):
                for j, o in enumerate(old_ids):
                    inter = len(new_members[n] & old_members[o])
                    if inter:
                        jaccard[i, j] = inter / len(new_members[n] | old_members[o])
            size = max(len(new_ids), len(old_ids))
            cost = np.ones((size, size))
            cost[:len(new_ids), :len(old_ids)] = 1 - jaccard
            for i, j in zip(*linear_sum_assignment(cost)):
                if i >= len(new_ids) or j >= len(old_ids):
                    continue   # padding row/column of the square cost matrix
                # Inherit at enough overlap, or when the old cluster lies entirely inside the new one:
                # it only grew (outliers matched in, or smaller clusters merged into it).
                contained = old_members[old_ids[j]] <= new_members[new_ids[i]]
                if jaccard[i, j] >= STABLE_ID_MIN_JACCARD or contained:
                    inherited[new_ids[i]] = (old_ids[j], float(jaccard[i, j]))

        # Fresh numbers start above everything this session has stored, in any iteration.
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(cluster_label), -1) + 1 FROM cluster_assignments WHERE session_id = %s",
                (self.session_id,)
            )
            next_fresh = int(cur.fetchone()[0])

        mapping = {}   # new label -> stable number
        for n in new_ids:
            if n in inherited:
                mapping[n] = inherited[n][0]
            else:
                mapping[n] = next_fresh
                next_fresh += 1

        stable = new_labels.copy()
        for n, number in mapping.items():
            stable[new_labels == n] = number

        kept = {old: round(j, 3) for old, j in inherited.values()}
        retired = sorted(set(old_ids) - set(kept))
        fresh = sorted(mapping[n] for n in new_ids if n not in inherited)
        logger.info(f"Stable cluster numbers: kept {kept} (number: jaccard), retired {retired}, fresh {fresh}")
        return stable

    def _load_previous_labels(self):
        """
        Load cluster labels from the most recent iteration
        Returns numpy array of labels matching the feature vector order (sorted by image_id)

        Returns:
            labels: numpy array of cluster labels or None if not found
        """
        try:
            with self.conn.cursor() as cur:
                # Get latest iteration
                cur.execute("""
                    SELECT MAX(iteration) FROM cluster_assignments
                    WHERE session_id = %s
                """, (self.session_id,))
                result = cur.fetchone()
                latest_iteration = result[0] if result and result[0] is not None else None

                if latest_iteration is None:
                    logger.error("No previous clustering iterations found")
                    return None

                logger.info(f"Loading labels from iteration {latest_iteration}")

                # Get labels in same order as features (by uploaded_images.id)
                # IMPORTANT: Exclude outlier suggestions (is_outlier_suggestion = TRUE)
                # as they are display-only duplicates. User feedback is in cluster_feedback table.
                cur.execute("""
                    SELECT ca.cluster_label
                    FROM cluster_assignments ca
                    JOIN uploaded_images ui ON ca.image_id = ui.id
                    WHERE ca.session_id = %s AND ca.iteration = %s
                      AND (ca.is_outlier_suggestion = FALSE OR ca.is_outlier_suggestion IS NULL)
                    ORDER BY ui.id
                """, (self.session_id, latest_iteration))

                labels = np.array([row[0] for row in cur.fetchall()])

                if len(labels) == 0:
                    logger.error("No labels found for previous iteration")
                    return None

                return labels

        except Exception as e:
            logger.error(f"Error loading previous labels: {e}", exc_info=True)
            return None

    def compute_medoids(self, labels):
        """
        Compute medoid (most representative sample) for each cluster using cosine distance
        Args:
            labels: Cluster labels for each sample

        Returns:
            medoids: Dictionary mapping cluster_id -> sample_index
        """
        if self.features is None:
            self.features = self._load_features()

        if self.features is None:
            logger.error("Features not available for medoid computation")
            raise ValueError("Features required for medoid computation")

        medoids = {}
        unique_labels = set(labels)

        # Remove outlier label (-1) 
        if -1 in unique_labels:
            unique_labels.remove(-1)

        logger.info(f"Computing medoids for {len(unique_labels)} clusters using cosine distance...")

        for cluster_id in unique_labels:
            cluster_indices = np.where(labels == cluster_id)[0]

            if len(cluster_indices) == 0:
                continue

            cluster_features = self.features[cluster_indices]

            # compute cosine distance matrix for a particular cluster
            cluster_distances = cosine_distances(cluster_features)

            # Medoid is the point with minimum sum of distances to all others
            sum_distances = cluster_distances.sum(axis=1)
            medoid_idx_in_cluster = np.argmin(sum_distances)
            medoid_idx = cluster_indices[medoid_idx_in_cluster]

            medoids[int(cluster_id)] = int(medoid_idx)

        logger.info(f"Computed {len(medoids)} medoids for session {self.session_id}")
        return medoids

    def compute_similarities_to_medoids(self, features, labels, medoid_indices):
        """
        Compute cosine similarity between each sample and its cluster medoid.
        Args:
            features: numpy array of shape (N, feature_dim) - L2 normalized
            labels: numpy array of shape (N,) - cluster labels
            medoid_indices: dict {cluster_id: medoid_sample_index}
        Returns:
            similarities: dict {sample_index: similarity_score}
        """
        from sklearn.metrics.pairwise import cosine_similarity

        similarities = {}

        # Process each cluster independently (YOUR OPTIMIZATION)
        for cluster_id, medoid_idx in medoid_indices.items():
            # Skip outliers (cluster_label = -1)
            if cluster_id == -1:
                continue

            # Get medoid features
            medoid_features = features[medoid_idx].reshape(1, -1)

            # Find all samples in THIS cluster only
            cluster_mask = (labels == cluster_id)
            cluster_sample_indices = np.where(cluster_mask)[0]

            # Compute similarities only for images in this cluster
            for sample_idx in cluster_sample_indices:
                # Skip medoid itself 
                if sample_idx == medoid_idx:
                    continue

                sample_features = features[sample_idx].reshape(1, -1)
                similarity = cosine_similarity(medoid_features, sample_features)[0, 0]

              # Convert from [-1, 1] to [0, 1] range 
                similarity = (similarity + 1) / 2

                similarities[int(sample_idx)] = float(similarity)

        return similarities

    def get_outlier_suggestions(self, labels, medoid_indices, image_ids, iteration, top_k=5):
        """
        Get top-K outlier suggestions for each cluster based on similarity to medoid.
        Filters out outliers that already have ML/CL constraints with the medoid.

        Args:
            labels: Current cluster labels (numpy array)
            medoid_indices: dict {cluster_id: sample_index}
            image_ids: List of database image IDs
            iteration: Current iteration number
            top_k: Number of outliers to suggest per cluster (default: OUTLIER_SUGGESTIONS_PER_CLUSTER); 0 = none

        Returns:
            suggestions: dict {cluster_id: [(outlier_idx, similarity), ...]}
        """
        from sklearn.metrics.pairwise import cosine_similarity
        if top_k <= 0:
            logger.info("Outlier suggestions disabled (top_k=0) - none generated")
            return {}

        if self.features is None:
            self.features = self._load_features()

        if self.features is None:
            logger.error("Features not available for outlier suggestions")
            return {}

        # Find all outliers (label == -1)
        outlier_mask = (labels == -1)
        outlier_indices = np.where(outlier_mask)[0]

        if len(outlier_indices) == 0:
            logger.info("No outliers found - skipping outlier suggestions")
            return {}

        logger.info(f"Computing outlier suggestions: {len(outlier_indices)} outliers, {len(medoid_indices)} clusters")

        flank_of = self._load_flanks()   # {image_id: 'left' | 'right' | None}
        skipped_cross_flank = 0
        suggestions = {}

        for cluster_id, medoid_idx in medoid_indices.items():
            if cluster_id == -1:
                continue

            medoid_image_id = image_ids[medoid_idx]

            # Get existing constraints for this medoid
            constrained_image_ids = self._get_existing_constraints_for_medoid(medoid_image_id, iteration)

            # Get medoid features
            medoid_features = self.features[medoid_idx].reshape(1, -1)

            # Compute similarities to all outliers
            outlier_similarities = []
            for outlier_idx in outlier_indices:
                outlier_image_id = image_ids[outlier_idx]

                # Skip if constraint already exists
                if outlier_image_id in constrained_image_ids:
                    continue

                # Never suggest across flanks: stripes on one side say nothing about the other.
                # Unknown flank (NULL, non-tiger species) is never filtered.
                outlier_flank, medoid_flank = flank_of.get(outlier_image_id), flank_of.get(medoid_image_id)
                if outlier_flank and medoid_flank and outlier_flank != medoid_flank:
                    skipped_cross_flank += 1
                    continue

                outlier_features = self.features[outlier_idx].reshape(1, -1)
                sim = cosine_similarity(medoid_features, outlier_features)[0, 0]

                # Convert from [-1, 1] to [0, 1]
                sim = (sim + 1) / 2

                outlier_similarities.append((int(outlier_idx), float(sim)))

            # Sort by similarity DESC, take top K
            outlier_similarities.sort(key=lambda x: x[1], reverse=True)
            suggestions[cluster_id] = outlier_similarities[:top_k]

        total_suggestions = sum(len(v) for v in suggestions.values())
        logger.info(f"Generated {total_suggestions} outlier suggestions across {len(suggestions)} clusters "
                    f"({skipped_cross_flank} cross-flank pairs skipped)")

        return suggestions

    def _load_flanks(self):
        """{image_id: flank} for every crop in the session; empty dict on error (then no flank filtering)."""
        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    SELECT ui.id, ac.flank
                    FROM uploaded_images ui
                    JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                    WHERE ui.session_id = %s AND ac.detection_confidence > 0
                """, (self.session_id,))
                return {row[0]: row[1] for row in cur.fetchall()}
        except Exception as e:
            logger.error(f"Error loading flanks for session {self.session_id}: {e}")
            return {}

    def _get_existing_constraints_for_medoid(self, medoid_image_id, iteration):
        """
        Get all image IDs that have ML/CL constraints with this medoid.

        Args:
            medoid_image_id: Database ID of the medoid image
            iteration: Current iteration number

        Returns:
            set of image IDs with existing constraints
        """
        constrained_ids = set()

        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    SELECT image_id
                    FROM cluster_feedback
                    WHERE session_id = %s AND iteration <= %s AND medoid_id = %s
                """, (self.session_id, iteration, medoid_image_id))

                for row in cur.fetchall():
                    constrained_ids.add(row[0])
        except Exception as e:
            logger.error(f"Error getting constraints for medoid {medoid_image_id}: {e}")

        return constrained_ids

    def _store_features(self, features):
        """
        Store feature vectors in database (uploaded_images.embedding column)

        Args:
            features: numpy array of shape (n_samples, feature_dim)
        """
        try:
            # Also save features to disk for fast loading
            # matrix_dir = f"/home/anjaneyas/Main/reid/AIM-WC-Webapp/backend/uploads/reid/{self.session_id}"
            matrix_dir = os.path.join(REID_UPLOAD_DIR, self.session_id)

            os.makedirs(matrix_dir, exist_ok=True)
            features_path = os.path.join(matrix_dir, "features.npy")
            np.save(features_path, features)

            logger.info(f"Features saved to {features_path}, shape: {features.shape}")

        except Exception as e:
            logger.error(f"Error storing features: {e}")
            raise

    def _load_features(self):
        """
        Load feature vectors from disk

        Returns:
            features: numpy array or None if not found
        """
        try:
            # matrix_dir = f"/home/anjaneyas/Main/reid/AIM-WC-Webapp/backend/uploads/reid/{self.session_id}"
            matrix_dir = os.path.join(REID_UPLOAD_DIR, self.session_id)

            features_path = os.path.join(matrix_dir, "features.npy")

            if not os.path.exists(features_path):
                logger.error(f"Features file not found: {features_path}")
                return None

            features = np.load(features_path)
            logger.info(f"Loaded features from {features_path}, shape: {features.shape}")
            return features

        except Exception as e:
            logger.error(f"Error loading features: {e}")
            return None

    def _store_distance_matrix(self, distance_matrix):
        """
        Store Jaccard distance matrix to disk as .npy file

        Args:
            distance_matrix: numpy array of Jaccard pairwise distances
        """
        try:
            # Create directory if it doesn't exist
            # matrix_dir = f"/home/anjaneyas/Main/reid/AIM-WC-Webapp/backend/uploads/reid/{self.session_id}"
            matrix_dir = os.path.join(REID_UPLOAD_DIR, self.session_id)

            os.makedirs(matrix_dir, exist_ok=True)

            # Save matrix
            matrix_path = os.path.join(matrix_dir, "jaccard_distance_matrix.npy")
            np.save(matrix_path, distance_matrix)

            # Store metadata in database
            with self.conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO distance_matrices (session_id, file_path, matrix_shape)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, (
                    self.session_id,
                    matrix_path,
                    str(distance_matrix.shape)
                ))
                self.conn.commit()

            logger.info(f"Jaccard distance matrix saved to {matrix_path}")

        except Exception as e:
            logger.error(f"Error storing Jaccard distance matrix: {e}")
            raise

    def _load_distance_matrix(self):
        """
        Load Jaccard distance matrix from disk

        Returns:
            distance_matrix: numpy array or None if not found
        """
        try:
            with self.conn.cursor() as cur:
                cur.execute("""
                    SELECT file_path FROM distance_matrices
                    WHERE session_id = %s
                    ORDER BY created_at DESC
                    LIMIT 1
                """, (self.session_id,))

                result = cur.fetchone()
                if not result:
                    logger.warning(f"No Jaccard distance matrix found for session {self.session_id}")
                    return None

                matrix_path = result[0]
                if not os.path.exists(matrix_path):
                    logger.error(f"Jaccard distance matrix file not found: {matrix_path}")
                    return None

                distance_matrix = np.load(matrix_path)
                logger.info(f"Loaded Jaccard distance matrix from {matrix_path}, shape: {distance_matrix.shape}")
                return distance_matrix

        except Exception as e:
            logger.error(f"Error loading Jaccard distance matrix: {e}")
            return None

    def store_clustering_results(self, iteration, labels, image_ids, medoids, outlier_top_k=OUTLIER_SUGGESTIONS_PER_CLUSTER):
        """
        Store clustering results to database with similarity scores and outlier suggestions

        Args:
            iteration: Clustering iteration number
            labels: Cluster labels for each image
            image_ids: List of image IDs corresponding to labels
            medoids: Dictionary mapping cluster_id -> image_index
            outlier_top_k: Number of outlier suggestions per cluster (default: OUTLIER_SUGGESTIONS_PER_CLUSTER); 0 = none
        """
        try:
            # Load features if not already loaded
            if self.features is None:
                self.features = self._load_features()

            if self.features is None:
                logger.error("Features not available for similarity computation")
                raise ValueError("Features required for similarity computation")

            # Compute similarities to medoids
            logger.info(f"Computing similarities to medoids for iteration {iteration}...")
            similarities = self.compute_similarities_to_medoids(self.features, labels, medoids)
            logger.info(f"Computed {len(similarities)} similarity scores")

            # Get outlier suggestions for each cluster
            outlier_suggestions = self.get_outlier_suggestions(
                labels, medoids, image_ids, iteration, top_k=outlier_top_k
            )

            with self.conn.cursor() as cur:
                # Store cluster assignments with similarities
                for idx, (image_id, label) in enumerate(zip(image_ids, labels)):
                    is_medoid = False
                    similarity = None

                    # Check if this image is a medoid
                    if label != -1 and label in medoids:
                        if medoids[label] == idx:
                            is_medoid = True

                    # Get similarity score (None for medoids and outliers)
                    if not is_medoid and label != -1:
                        similarity = similarities.get(idx, None)

                    cur.execute("""
                        INSERT INTO cluster_assignments
                        (session_id, iteration, image_id, cluster_label, is_medoid,
                         similarity_to_medoid, is_outlier_suggestion, suggested_for_cluster)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (session_id, iteration, image_id, suggested_for_cluster)
                        DO UPDATE SET
                            cluster_label = EXCLUDED.cluster_label,
                            is_medoid = EXCLUDED.is_medoid,
                            similarity_to_medoid = EXCLUDED.similarity_to_medoid,
                            is_outlier_suggestion = EXCLUDED.is_outlier_suggestion
                    """, (
                        self.session_id,
                        iteration,
                        int(image_id),
                        int(label),
                        is_medoid,
                        similarity,
                        False,  # is_outlier_suggestion = False for regular assignments
                        None    # suggested_for_cluster = None for regular assignments
                    ))

                # Store outlier suggestions
                for cluster_id, outlier_list in outlier_suggestions.items():
                    for outlier_idx, outlier_similarity in outlier_list:
                        outlier_image_id = image_ids[outlier_idx]

                        cur.execute("""
                            INSERT INTO cluster_assignments
                            (session_id, iteration, image_id, cluster_label, is_medoid,
                             similarity_to_medoid, is_outlier_suggestion, suggested_for_cluster)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT (session_id, iteration, image_id, suggested_for_cluster)
                            DO UPDATE SET
                                similarity_to_medoid = EXCLUDED.similarity_to_medoid,
                                is_outlier_suggestion = EXCLUDED.is_outlier_suggestion
                        """, (
                            self.session_id,
                            iteration,
                            int(outlier_image_id),
                            -1,  # cluster_label = -1 (still an outlier)
                            False,
                            outlier_similarity,
                            True,  # is_outlier_suggestion = True
                            int(cluster_id)  # suggested_for_cluster
                        ))

                self.conn.commit()
                logger.info(f"Stored clustering iteration {iteration} for session {self.session_id}")

        except Exception as e:
            logger.error(f"Error storing clustering results: {e}")
            self.conn.rollback()
            raise

    def load_latest_labels(self):
        """
        Load the most recent cluster labels from database

        Returns:
            labels: numpy array of cluster labels
            iteration: iteration number
        """
        try:
            with self.conn.cursor() as cur:
                # Get latest iteration
                cur.execute("""
                    SELECT MAX(iteration) FROM cluster_assignments
                    WHERE session_id = %s
                """, (self.session_id,))

                latest_iteration = cur.fetchone()[0]
                if latest_iteration is None:
                    logger.warning(f"No clustering results found for session {self.session_id}")
                    return None, None

                # Get labels for latest iteration
                cur.execute("""
                    SELECT image_id, cluster_label
                    FROM cluster_assignments
                    WHERE session_id = %s AND iteration = %s
                    ORDER BY image_id
                """, (self.session_id, latest_iteration))

                results = cur.fetchall()
                labels = np.array([row[1] for row in results])

                logger.info(f"Loaded labels for iteration {latest_iteration}: {len(labels)} samples")
                return labels, latest_iteration

        except Exception as e:
            logger.error(f"Error loading latest labels: {e}")
            return None, None
