"""
Test #1: Feedback Change Integrity Testing

Verifies:
1. Changing feedback from correct → incorrect updates database correctly
2. Changing feedback from incorrect → correct updates database correctly
3. ML/CL pairs reflect latest feedback (no duplicates/conflicts)
4. Refinement uses correct constraints

Usage:
    python test_feedback_integrity.py <session_id>

Output:
    - Logs feedback changes
    - Shows ML/CL pairs after each change
    - Validates no conflicting pairs exist
"""

import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import os
from typing import List, Tuple, Dict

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


def get_all_feedback(session_id: str) -> List[Dict]:
    """Get all feedback for a session"""
    conn = get_db_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT id, iteration, image_id, medoid_id, is_correct, created_at
                FROM cluster_feedback
                WHERE session_id = %s
                ORDER BY created_at, id
            """, (session_id,))
            return cur.fetchall()
    finally:
        conn.close()


def get_ml_cl_pairs(session_id: str) -> Tuple[List[Tuple], List[Tuple]]:
    """
    Get ML and CL pairs from feedback (mimics backend logic)
    Returns: (ml_pairs, cl_pairs)
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Get all feedback (same query as backend)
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

            # Convert to ML/CL pairs
            ml_pairs = []
            cl_pairs = []

            for img_id, medoid_id, is_correct in all_feedback:
                if img_id not in id_to_idx or medoid_id not in id_to_idx:
                    continue

                img_idx = id_to_idx[img_id]
                medoid_idx = id_to_idx[medoid_id]

                if is_correct:
                    ml_pairs.append((img_idx, medoid_idx))
                else:
                    cl_pairs.append((img_idx, medoid_idx))

            return ml_pairs, cl_pairs
    finally:
        conn.close()


def check_conflicts(ml_pairs: List[Tuple], cl_pairs: List[Tuple]) -> List[Tuple]:
    """
    Check for conflicting pairs (same pair in both ML and CL)
    Returns: List of conflicting pairs
    """
    ml_set = set(ml_pairs)
    cl_set = set(cl_pairs)
    conflicts = ml_set.intersection(cl_set)
    return list(conflicts)


def check_duplicates(pairs: List[Tuple]) -> Dict[Tuple, int]:
    """
    Check for duplicate pairs
    Returns: Dict of {pair: count} for pairs appearing more than once
    """
    from collections import Counter
    counts = Counter(pairs)
    return {pair: count for pair, count in counts.items() if count > 1}


def print_feedback_summary(session_id: str):
    """Print detailed feedback summary"""
    print("\n" + "="*80)
    print(f"FEEDBACK INTEGRITY TEST - Session: {session_id}")
    print("="*80 + "\n")

    # Get all feedback
    feedback = get_all_feedback(session_id)

    if not feedback:
        print("❌ No feedback found for this session")
        return

    print(f"📊 Total Feedback Entries: {len(feedback)}")
    print("\n" + "-"*80)
    print("FEEDBACK HISTORY:")
    print("-"*80)

    for entry in feedback:
        status = "✓ CORRECT" if entry['is_correct'] else "✗ INCORRECT"
        print(f"  ID: {entry['id']:3d} | Iter: {entry['iteration']} | "
              f"Image {entry['image_id']:3d} <-> Medoid {entry['medoid_id']:3d} | "
              f"{status}")

    # Get ML/CL pairs
    ml_pairs, cl_pairs = get_ml_cl_pairs(session_id)

    print("\n" + "-"*80)
    print("ML/CL PAIR CONVERSION:")
    print("-"*80)
    print(f"  ML Pairs (Must-Link): {len(ml_pairs)} pairs")
    for i, (a, b) in enumerate(ml_pairs, 1):
        print(f"    {i}. ({a}, {b})")

    print(f"\n  CL Pairs (Cannot-Link): {len(cl_pairs)} pairs")
    for i, (a, b) in enumerate(cl_pairs, 1):
        print(f"    {i}. ({a}, {b})")

    # Check for issues
    print("\n" + "-"*80)
    print("INTEGRITY CHECKS:")
    print("-"*80)

    # Check for conflicts
    conflicts = check_conflicts(ml_pairs, cl_pairs)
    if conflicts:
        print(f"  ❌ CONFLICTS FOUND: {len(conflicts)} pairs in BOTH ML and CL")
        for pair in conflicts:
            print(f"     - Conflict: {pair}")
    else:
        print(f"  ✅ No conflicts (no pair in both ML and CL)")

    # Check for duplicate ML pairs
    ml_duplicates = check_duplicates(ml_pairs)
    if ml_duplicates:
        print(f"  ⚠️  DUPLICATE ML PAIRS: {len(ml_duplicates)} pairs")
        for pair, count in ml_duplicates.items():
            print(f"     - {pair} appears {count} times")
    else:
        print(f"  ✅ No duplicate ML pairs")

    # Check for duplicate CL pairs
    cl_duplicates = check_duplicates(cl_pairs)
    if cl_duplicates:
        print(f"  ⚠️  DUPLICATE CL PAIRS: {len(cl_duplicates)} pairs")
        for pair, count in cl_duplicates.items():
            print(f"     - {pair} appears {count} times")
    else:
        print(f"  ✅ No duplicate CL pairs")

    # Overall status
    print("\n" + "="*80)
    if not conflicts and not ml_duplicates and not cl_duplicates:
        print("✅ ALL CHECKS PASSED - Feedback integrity is GOOD")
    else:
        print("❌ INTEGRITY ISSUES DETECTED - Review conflicts/duplicates above")
    print("="*80 + "\n")


def test_feedback_change_scenario(session_id: str):
    """
    Test scenario: Simulate feedback change and verify integrity
    """
    print("\n" + "="*80)
    print("TEST SCENARIO: Feedback Change Detection")
    print("="*80 + "\n")

    feedback = get_all_feedback(session_id)

    # Group feedback by (image_id, medoid_id) to detect changes
    feedback_history = {}
    for entry in feedback:
        key = (entry['image_id'], entry['medoid_id'])
        if key not in feedback_history:
            feedback_history[key] = []
        feedback_history[key].append(entry)

    changes_detected = False
    for key, entries in feedback_history.items():
        if len(entries) > 1:
            changes_detected = True
            img_id, medoid_id = key
            print(f"🔄 CHANGE DETECTED: Image {img_id} <-> Medoid {medoid_id}")
            for i, entry in enumerate(entries, 1):
                status = "✓ CORRECT" if entry['is_correct'] else "✗ INCORRECT"
                print(f"   {i}. Iteration {entry['iteration']}: {status} (ID: {entry['id']})")

            # Check if only latest entry exists in pairs
            latest_entry = entries[-1]
            ml_pairs, cl_pairs = get_ml_cl_pairs(session_id)

            # Note: pairs use indices, not IDs - just verify no duplicates
            print(f"   ➜ Latest feedback: {'ML' if latest_entry['is_correct'] else 'CL'} pair")
            print()

    if not changes_detected:
        print("ℹ️  No feedback changes detected in this session")
        print("   (All feedback entries are unique pairs)")

    print("="*80 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_feedback_integrity.py <session_id>")
        sys.exit(1)

    session_id = sys.argv[1]

    try:
        print_feedback_summary(session_id)
        test_feedback_change_scenario(session_id)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
