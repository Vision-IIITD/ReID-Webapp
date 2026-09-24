"""
Test #2: ML/CL Pair Integrity & Constraint Enforcement Testing

Verifies:
1. CL pairs prevent images from being clustered together
2. ML pairs encourage images to be in same cluster
3. Constraints persist even when medoids change
4. Real-time monitoring of constraint violations

Usage:
    # Monitor specific session
    python test_mlcl_integrity.py <session_id>

    # Watch mode (refreshes every 5 seconds)
    python test_mlcl_integrity.py <session_id> --watch

Output:
    - Shows cluster assignments per iteration
    - Highlights constraint violations
    - Tracks medoid changes
    - Color-coded violations
"""

import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import os
import time
from typing import List, Tuple, Dict
from collections import defaultdict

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


def get_feedback_pairs(session_id: str) -> Tuple[List[Tuple], List[Tuple], Dict]:
    """
    Get ML/CL pairs and ID mapping
    Returns: (ml_pairs_as_ids, cl_pairs_as_ids, id_to_idx)
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Get all feedback
            cur.execute("""
                SELECT image_id, medoid_id, is_correct
                FROM cluster_feedback
                WHERE session_id = %s
                ORDER BY iteration, id
            """, (session_id,))
            all_feedback = cur.fetchall()

            # Get ID to index mapping
            cur.execute("""
                SELECT ui.id, ROW_NUMBER() OVER (ORDER BY ui.id) - 1 as idx
                FROM uploaded_images ui
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ui.session_id = %s AND ac.detection_confidence > 0
                ORDER BY ui.id
            """, (session_id,))
            id_to_idx = {row[0]: row[1] for row in cur.fetchall()}
            idx_to_id = {v: k for k, v in id_to_idx.items()}

            # Convert to pairs (keep as image IDs for easier reading)
            ml_pairs_ids = []
            cl_pairs_ids = []

            for img_id, medoid_id, is_correct in all_feedback:
                if img_id not in id_to_idx or medoid_id not in id_to_idx:
                    continue

                if is_correct:
                    ml_pairs_ids.append((img_id, medoid_id))
                else:
                    cl_pairs_ids.append((img_id, medoid_id))

            return ml_pairs_ids, cl_pairs_ids, id_to_idx
    finally:
        conn.close()


def get_cluster_assignments(session_id: str, iteration: int) -> Dict[int, List[int]]:
    """
    Get cluster assignments for an iteration
    Returns: {cluster_id: [image_id1, image_id2, ...]}
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT cluster_label, image_id
                FROM cluster_assignments
                WHERE session_id = %s AND iteration = %s AND cluster_label >= 0
                ORDER BY cluster_label, image_id
            """, (session_id, iteration))

            clusters = defaultdict(list)
            for cluster_id, image_id in cur.fetchall():
                clusters[cluster_id].append(image_id)

            return dict(clusters)
    finally:
        conn.close()


def get_medoids(session_id: str, iteration: int) -> Dict[int, int]:
    """
    Get medoids for an iteration
    Returns: {cluster_id: medoid_image_id}
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT cluster_label, image_id
                FROM cluster_assignments
                WHERE session_id = %s AND iteration = %s AND is_medoid = TRUE
                ORDER BY cluster_label
            """, (session_id, iteration))

            return {row[0]: row[1] for row in cur.fetchall()}
    finally:
        conn.close()


def check_cl_violations(clusters: Dict[int, List[int]], cl_pairs: List[Tuple]) -> List[Dict]:
    """
    Check if any CL pairs are in the same cluster (VIOLATION)
    Returns: List of violations with details
    """
    violations = []

    for cluster_id, images in clusters.items():
        images_set = set(images)

        for img_a, img_b in cl_pairs:
            if img_a in images_set and img_b in images_set:
                violations.append({
                    'type': 'CL_VIOLATION',
                    'cluster_id': cluster_id,
                    'image_a': img_a,
                    'image_b': img_b,
                    'pair': (img_a, img_b)
                })

    return violations


def check_ml_compliance(clusters: Dict[int, List[int]], ml_pairs: List[Tuple]) -> Dict:
    """
    Check ML pair compliance
    Returns: {
        'together': [...],  # ML pairs in same cluster 
        'separated': [...]  # ML pairs in different clusters 
    }
    """
    together = []
    separated = []

    # Build image to cluster mapping
    img_to_cluster = {}
    for cluster_id, images in clusters.items():
        for img_id in images:
            img_to_cluster[img_id] = cluster_id

    for img_a, img_b in ml_pairs:
        if img_a in img_to_cluster and img_b in img_to_cluster:
            if img_to_cluster[img_a] == img_to_cluster[img_b]:
                together.append({
                    'pair': (img_a, img_b),
                    'cluster_id': img_to_cluster[img_a]
                })
            else:
                separated.append({
                    'pair': (img_a, img_b),
                    'cluster_a': img_to_cluster[img_a],
                    'cluster_b': img_to_cluster[img_b]
                })

    return {'together': together, 'separated': separated}


def get_all_iterations(session_id: str) -> List[int]:
    """Get all iteration numbers for a session"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT DISTINCT iteration
                FROM cluster_assignments
                WHERE session_id = %s
                ORDER BY iteration
            """, (session_id,))
            return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


def print_constraint_report(session_id: str):
    """Print comprehensive constraint enforcement report"""
    print("\n" + "="*100)
    print(f"ML/CL PAIR INTEGRITY TEST - Session: {session_id}")
    print("="*100 + "\n")

    # Get feedback pairs
    ml_pairs, cl_pairs, id_to_idx = get_feedback_pairs(session_id)

    print("📋 CONSTRAINT SUMMARY:")
    print("-"*100)
    print(f"  ML Pairs (Must-Link): {len(ml_pairs)} constraints")
    for i, (a, b) in enumerate(ml_pairs, 1):
        print(f"    {i}. Image {a:3d} MUST be with Image {b:3d}")

    print(f"\n  CL Pairs (Cannot-Link): {len(cl_pairs)} constraints")
    for i, (a, b) in enumerate(cl_pairs, 1):
        print(f"    {i}. Image {a:3d} CANNOT be with Image {b:3d}")

    # Get all iterations
    iterations = get_all_iterations(session_id)

    if not iterations:
        print("\n❌ No cluster assignments found for this session")
        return

    print(f"\n\n📊 CONSTRAINT ENFORCEMENT ACROSS ITERATIONS:")
    print("="*100)

    for iteration in iterations:
        print(f"\n{'─'*100}")
        print(f"ITERATION {iteration}")
        print(f"{'─'*100}\n")

        # Get assignments and medoids
        clusters = get_cluster_assignments(session_id, iteration)
        medoids = get_medoids(session_id, iteration)

        print(f"  Clusters: {len(clusters)}")
        for cluster_id, images in sorted(clusters.items()):
            medoid_id = medoids.get(cluster_id, None)
            medoid_str = f" [Medoid: {medoid_id}]" if medoid_id else ""
            print(f"    Cluster {cluster_id}{medoid_str}: {len(images)} images")

        # Check CL violations
        cl_violations = check_cl_violations(clusters, cl_pairs)

        print(f"\n  🔴 CL VIOLATIONS (Same cluster but CANNOT link):")
        if cl_violations:
            print(f"     ❌ FOUND {len(cl_violations)} VIOLATIONS:")
            for v in cl_violations:
                print(f"        - Cluster {v['cluster_id']}: "
                      f"Image {v['image_a']} and {v['image_b']} are TOGETHER (should be separated!)")
        else:
            print(f"     ✅ No violations - All CL pairs are in DIFFERENT clusters")

        # Check ML compliance
        ml_status = check_ml_compliance(clusters, ml_pairs)

        print(f"\n  🟢 ML COMPLIANCE (Same cluster and MUST link):")
        print(f"     ✅ Together: {len(ml_status['together'])} pairs (GOOD)")
        for item in ml_status['together']:
            print(f"        - Cluster {item['cluster_id']}: "
                  f"Image {item['pair'][0]} and {item['pair'][1]}")

        print(f"\n    ❌ Separated: {len(ml_status['separated'])} pairs (SHOULD NOT HAPPEN)")
        if ml_status['separated']:
            print(f"     ❌ FOUND {len(ml_status['seperated'])} VIOLATIONS:")
            for item in ml_status['separated']:
                print(f"        - Image {item['pair'][0]} (Cluster {item['cluster_a']}) "
                      f"separated from Image {item['pair'][1]} (Cluster {item['cluster_b']})")

    # Final summary
    print(f"\n\n{'='*100}")
    print("FINAL ASSESSMENT:")
    print("="*100)

    # Check latest iteration
    latest_iteration = max(iterations)
    clusters = get_cluster_assignments(session_id, latest_iteration)
    cl_violations = check_cl_violations(clusters, cl_pairs)
    ml_status = check_ml_compliance(clusters, ml_pairs)

    if cl_violations:
        print(f"❌ FAILED: {len(cl_violations)} CL violations in latest iteration")
        print("   → Constrained clustering is NOT working properly")
    else:
        print(f"✅ PASSED: No CL violations - All cannot-link pairs are separated")

    # ml_together_pct = (len(ml_status['together']) / len(ml_pairs) * 100) if ml_pairs else 100
    # print(f"\nℹ️  ML Compliance: {ml_together_pct:.1f}% ({len(ml_status['together'])}/{len(ml_pairs)}) together")
    # if ml_together_pct < 50:
    #     print("   ⚠️  Low compliance - Consider adjusting clustering parameters")

    if len(ml_status['seperated']) > 0:
        print(f"❌ FAILED: {len(ml_status['seperated'])} ML violations in latest iteration")
        print("   → Constrained clustering is NOT working properly")


    print("="*100 + "\n")


def watch_mode(session_id: str, interval: int = 5):
    """Watch mode - refresh every interval seconds"""
    print("👁️  WATCH MODE ENABLED - Refreshing every {} seconds (Ctrl+C to exit)\n".format(interval))

    try:
        while True:
            # Clear screen (works on Unix/Linux/Mac)
            os.system('clear' if os.name != 'nt' else 'cls')
            print_constraint_report(session_id)
            print(f"\n⏱️  Refreshing in {interval}s... (Press Ctrl+C to stop)")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n\n👋 Watch mode stopped")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python test_mlcl_integrity.py <session_id>")
        print("  python test_mlcl_integrity.py <session_id> --watch")
        sys.exit(1)

    session_id = sys.argv[1]
    watch = '--watch' in sys.argv

    try:
        if watch:
            watch_mode(session_id)
        else:
            print_constraint_report(session_id)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
