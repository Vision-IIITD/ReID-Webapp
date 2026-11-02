"""
Test #3: Accuracy Evaluation for Labeled Dataset

Evaluates clustering as a classification task using ground truth labels.

Metrics Computed:
1. Purity - Percentage of correct assignments per cluster
2. NMI (Normalized Mutual Information) - Information-theoretic metric
3. ARI (Adjusted Rand Index) - Agreement with true labels
4. F1-Score per identity - Precision and recall for each true identity
5. Confusion matrix - Which identities get mixed

Usage:
    python test_accuracy_evaluation.py <session_id> <ground_truth_file>

Ground Truth File Format (CSV):
    image_filename,true_identity
    IMG_001.jpg,tiger_001
    IMG_002.jpg,tiger_001
    IMG_003.jpg,tiger_002
    ...

Output:
    - Overall metrics (Purity, NMI, ARI)
    - Per-identity F1 scores
    - Confusion matrix
    - Cluster composition breakdown
"""

import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import os
import csv
from typing import Dict, List, Tuple
from collections import Counter, defaultdict
import numpy as np
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    precision_recall_fscore_support,
    confusion_matrix as sklearn_confusion_matrix
)

# Load environment variables
load_dotenv()

DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'wildlife_db'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', '')
}


def get_db_connection():
    """Get database connection"""
    return psycopg2.connect(**DB_CONFIG)


def load_ground_truth(filepath: str) -> Dict[str, str]:
    """
    Load ground truth labels from CSV
    Returns: {filename: true_identity}
    """
    ground_truth = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row['image_filename'].strip()
            identity = row['true_identity'].strip()
            ground_truth[filename] = identity
    return ground_truth


def get_cluster_assignments_with_filenames(session_id: str, iteration: int) -> Dict[str, int]:
    """
    Get cluster assignments with original filenames
    Returns: {filename: cluster_label}
    """
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT ui.image_path, ca.cluster_label
                FROM cluster_assignments ca
                JOIN uploaded_images ui ON ca.image_id = ui.id
                WHERE ca.session_id = %s AND ca.iteration = %s AND ca.cluster_label >= 0
                ORDER BY ui.image_path
            """, (session_id, iteration))

            assignments = {}
            for row in cur.fetchall():
                # Extract filename from path (handle various formats)
                path = row['image_path']
                filename = os.path.basename(path)
                assignments[filename] = row['cluster_label']

            return assignments
    finally:
        conn.close()


def match_ground_truth_to_clusters(ground_truth: Dict, cluster_assignments: Dict) -> Tuple[List, List]:
    """
    Match ground truth identities to cluster assignments
    Returns: (true_labels, predicted_labels) as lists
    """
    true_labels = []
    pred_labels = []

    for filename, cluster_label in cluster_assignments.items():
        if filename in ground_truth:
            true_labels.append(ground_truth[filename])
            pred_labels.append(cluster_label)

    return true_labels, pred_labels


def compute_purity(true_labels: List, pred_labels: List) -> float:
    """
    Compute purity metric
    Purity = (1/N) * Σ max_j |cluster_i ∩ class_j|
    """
    # Group by predicted cluster
    clusters = defaultdict(list)
    for true_label, pred_label in zip(true_labels, pred_labels):
        clusters[pred_label].append(true_label)

    total_correct = 0
    for cluster_members in clusters.values():
        # Find majority class in this cluster
        most_common_count = Counter(cluster_members).most_common(1)[0][1]
        total_correct += most_common_count

    purity = total_correct / len(true_labels) if len(true_labels) > 0 else 0
    return purity


def compute_cluster_composition(true_labels: List, pred_labels: List) -> Dict:
    """
    Analyze cluster composition
    Returns: {cluster_id: {identity: count}}
    """
    composition = defaultdict(lambda: defaultdict(int))

    for true_label, pred_label in zip(true_labels, pred_labels):
        composition[pred_label][true_label] += 1

    return dict(composition)


def assign_clusters_to_identities(composition: Dict) -> Dict[int, str]:
    """
    Assign each cluster to its majority identity
    Returns: {cluster_id: best_identity}
    """
    cluster_to_identity = {}
    for cluster_id, identity_counts in composition.items():
        best_identity = max(identity_counts.items(), key=lambda x: x[1])[0]
        cluster_to_identity[cluster_id] = best_identity
    return cluster_to_identity


def compute_identity_metrics(true_labels: List, pred_labels: List, cluster_to_identity: Dict) -> Dict:
    """
    Compute precision, recall, F1 per true identity
    """
    # Convert cluster labels to identity labels based on mapping
    pred_identities = [cluster_to_identity.get(pred, f"cluster_{pred}") for pred in pred_labels]

    # Get unique identities
    unique_identities = sorted(set(true_labels))

    # Compute metrics per identity
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        pred_identities,
        labels=unique_identities,
        average=None,
        zero_division=0
    )

    # Package results
    identity_metrics = {}
    for i, identity in enumerate(unique_identities):
        identity_metrics[identity] = {
            'precision': precision[i],
            'recall': recall[i],
            'f1': f1[i],
            'support': support[i]
        }

    # Compute macro averages
    identity_metrics['MACRO_AVERAGE'] = {
        'precision': np.mean(precision),
        'recall': np.mean(recall),
        'f1': np.mean(f1),
        'support': np.sum(support)
    }

    return identity_metrics


def print_evaluation_report(session_id: str, ground_truth_file: str, iteration: int = None):
    """Print comprehensive evaluation report"""
    print("\n" + "="*100)
    print(f"ACCURACY EVALUATION - Session: {session_id}")
    print("="*100 + "\n")

    # Load ground truth
    print(f"📂 Loading ground truth from: {ground_truth_file}")
    ground_truth = load_ground_truth(ground_truth_file)
    print(f"   ✅ Loaded {len(ground_truth)} labeled images")

    # Get cluster assignments
    if iteration is None:
        # Get latest iteration
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s
                """, (session_id,))
                iteration = cur.fetchone()[0]
        finally:
            conn.close()

    print(f"   Using iteration: {iteration}")

    cluster_assignments = get_cluster_assignments_with_filenames(session_id, iteration)
    print(f"   ✅ Loaded {len(cluster_assignments)} cluster assignments\n")

    # Match ground truth to clusters
    true_labels, pred_labels = match_ground_truth_to_clusters(ground_truth, cluster_assignments)

    if not true_labels:
        print("❌ Error: No matching images between ground truth and cluster assignments")
        print("   Check that filenames in ground truth file match uploaded images")
        return

    print(f"✅ Matched {len(true_labels)} images for evaluation\n")

    # Compute overall metrics
    print("="*100)
    print("OVERALL CLUSTERING METRICS:")
    print("="*100 + "\n")

    purity = compute_purity(true_labels, pred_labels)
    nmi = normalized_mutual_info_score(true_labels, pred_labels)
    ari = adjusted_rand_score(true_labels, pred_labels)

    print(f"  Purity:  {purity:.4f}  (Higher is better, max=1.0)")
    print(f"  NMI:     {nmi:.4f}  (Normalized Mutual Information, max=1.0)")
    print(f"  ARI:     {ari:.4f}  (Adjusted Rand Index, max=1.0)")

    print("\n  Interpretation:")
    if purity >= 0.9:
        print("    ✅ Excellent purity - Clusters are very homogeneous")
    elif purity >= 0.7:
        print("    ✓ Good purity - Most clusters have majority identity")
    elif purity >= 0.5:
        print("    ⚠️  Moderate purity - Clusters are somewhat mixed")
    else:
        print("    ❌ Low purity - Clusters are highly mixed")

    # Cluster composition
    print("\n" + "="*100)
    print("CLUSTER COMPOSITION ANALYSIS:")
    print("="*100 + "\n")

    composition = compute_cluster_composition(true_labels, pred_labels)
    cluster_to_identity = assign_clusters_to_identities(composition)

    print(f"  Total Clusters: {len(composition)}")
    print(f"  True Identities: {len(set(true_labels))}\n")

    for cluster_id in sorted(composition.keys()):
        identity_counts = composition[cluster_id]
        total = sum(identity_counts.values())
        majority_identity = cluster_to_identity[cluster_id]
        majority_count = identity_counts[majority_identity]
        majority_pct = (majority_count / total) * 100

        print(f"  Cluster {cluster_id:3d} → {majority_identity:20s} "
              f"({majority_count:3d}/{total:3d} = {majority_pct:5.1f}%)")

        # Show breakdown if multiple identities
        if len(identity_counts) > 1:
            for identity, count in sorted(identity_counts.items(), key=lambda x: -x[1]):
                if identity != majority_identity:
                    pct = (count / total) * 100
                    print(f"              ├─ {identity:20s} ({count:3d} = {pct:5.1f}%)")

    # Per-identity metrics
    print("\n" + "="*100)
    print("PER-IDENTITY PERFORMANCE (Treating as Classification):")
    print("="*100 + "\n")

    identity_metrics = compute_identity_metrics(true_labels, pred_labels, cluster_to_identity)

    print(f"  {'Identity':<25s}  {'Precision':>10s}  {'Recall':>10s}  {'F1-Score':>10s}  {'Support':>10s}")
    print(f"  {'-'*25}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")

    for identity in sorted(identity_metrics.keys()):
        if identity == 'MACRO_AVERAGE':
            continue
        metrics = identity_metrics[identity]
        print(f"  {identity:<25s}  {metrics['precision']:>10.4f}  {metrics['recall']:>10.4f}  "
              f"{metrics['f1']:>10.4f}  {metrics['support']:>10.0f}")

    # Macro average
    print(f"  {'-'*25}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    avg_metrics = identity_metrics['MACRO_AVERAGE']
    print(f"  {'MACRO AVERAGE':<25s}  {avg_metrics['precision']:>10.4f}  {avg_metrics['recall']:>10.4f}  "
          f"{avg_metrics['f1']:>10.4f}  {avg_metrics['support']:>10.0f}")

    # Summary
    print("\n" + "="*100)
    print("FINAL ASSESSMENT:")
    print("="*100 + "\n")

    avg_f1 = avg_metrics['f1']
    if avg_f1 >= 0.9:
        print(f"  ✅ EXCELLENT (F1: {avg_f1:.4f}) - Clustering performs like a strong classifier")
    elif avg_f1 >= 0.7:
        print(f"  ✓  GOOD (F1: {avg_f1:.4f}) - Clustering is effective for most identities")
    elif avg_f1 >= 0.5:
        print(f"  ⚠️  MODERATE (F1: {avg_f1:.4f}) - Clustering has moderate accuracy")
    else:
        print(f"  ❌ LOW (F1: {avg_f1:.4f}) - Clustering struggles to separate identities")

    print("\n" + "="*100 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python test_accuracy_evaluation.py <session_id> <ground_truth_csv>")
        print("\nGround truth CSV format:")
        print("  image_filename,true_identity")
        print("  IMG_001.jpg,tiger_001")
        print("  IMG_002.jpg,tiger_001")
        print("  ...")
        sys.exit(1)

    session_id = sys.argv[1]
    ground_truth_file = sys.argv[2]

    if not os.path.exists(ground_truth_file):
        print(f"❌ Error: Ground truth file not found: {ground_truth_file}")
        sys.exit(1)

    try:
        print_evaluation_report(session_id, ground_truth_file)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
