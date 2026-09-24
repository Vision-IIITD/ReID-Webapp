"""
Usage:
    # Test existing session with N random iterations
    python test_automated_constraints.py <session_id> --iterations 5

    # Test with specific number of constraints per iteration
    python test_automated_constraints.py <session_id> --iterations 5 --constraints-per-iter 3

    # Enable constraint modification (change ML to CL or vice versa)
    python test_automated_constraints.py <session_id> --iterations 5 --allow-modifications

    # Verbose mode (show detailed logs)
    python test_automated_constraints.py <session_id> --iterations 5 --verbose
"""

import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv
import os
import time
import random
from typing import List, Tuple, Dict, Optional
from collections import defaultdict
from datetime import datetime

# Load environment variables
load_dotenv()

DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'wildlife_db'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', '')
}


class AutomatedConstraintTester:
    def __init__(self, session_id: str, verbose: bool = False):
        self.session_id = session_id
        self.verbose = verbose
        self.test_log = []
        self.violations_found = []

    def log(self, message: str, level: str = "INFO"):
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        self.test_log.append(log_entry)
        if self.verbose or level in ["ERROR", "VIOLATION"]:
            print(log_entry)

    def get_db_connection(self):
        return psycopg2.connect(**DB_CONFIG)

    def get_current_iteration(self) -> int:
        conn = self.get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT MAX(iteration)
                    FROM cluster_assignments
                    WHERE session_id = %s
                """, (self.session_id,))
                result = cur.fetchone()[0]
                return result if result is not None else -1
        finally:
            conn.close()

    def get_cluster_structure(self, iteration: int) -> Dict[int, List[int]]:
        """
        Get cluster structure for an iteration
        Returns: {cluster_id: [image_ids]}
        """
        conn = self.get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT cluster_label, image_id, is_medoid
                    FROM cluster_assignments
                    WHERE session_id = %s AND iteration = %s AND cluster_label >= 0
                    ORDER BY cluster_label, image_id
                """, (self.session_id, iteration))

                clusters = defaultdict(lambda: {'images': [], 'medoid': None})
                for cluster_id, image_id, is_medoid in cur.fetchall():
                    clusters[cluster_id]['images'].append(image_id)
                    if is_medoid:
                        clusters[cluster_id]['medoid'] = image_id

                return dict(clusters)
        finally:
            conn.close()

    def get_all_image_ids(self) -> List[int]:
        """Get all valid image IDs for the session"""
        conn = self.get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT ui.id
                    FROM uploaded_images ui
                    JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                    WHERE ui.session_id = %s AND ac.detection_confidence > 0
                    ORDER BY ui.id
                """, (self.session_id,))
                return [row[0] for row in cur.fetchall()]
        finally:
            conn.close()

    def get_existing_feedback(self) -> List[Dict]:
        """Get all existing feedback for the session"""
        conn = self.get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, iteration, image_id, medoid_id, is_correct
                    FROM cluster_feedback
                    WHERE session_id = %s
                    ORDER BY iteration, id
                """, (self.session_id,))

                return [
                    {
                        'id': row[0],
                        'iteration': row[1],
                        'image_id': row[2],
                        'medoid_id': row[3],
                        'is_correct': row[4]
                    }
                    for row in cur.fetchall()
                ]
        finally:
            conn.close()

    def generate_random_feedback(
        self,
        num_constraints: int,
        allow_modifications: bool = False
    ) -> List[Dict]:
        """
        Generate random ML/CL feedback

        Args:
            num_constraints: Number of new constraints to generate
            allow_modifications: If True, may modify existing feedback

        Returns:
            List of feedback dictionaries
        """
        current_iter = self.get_current_iteration() # returns latest clustering iteration #
        clusters = self.get_cluster_structure(current_iter) # returns dictionary of clusters

        if not clusters:
            self.log("No clusters found. Cannot generate feedback.", "ERROR")
            return []

        feedback = []
        existing_feedback = self.get_existing_feedback()
        existing_pairs = {(f['image_id'], f['medoid_id']) for f in existing_feedback}

        # approach 1: modify existing feedback (if allowed)
        # if allow_modifications and existing_feedback and random.random() < 0.3:
        #     to_modify = random.choice(existing_feedback)
        #     feedback.append({
        #         'image_id': to_modify['image_id'],
        #         'medoid_id': to_modify['medoid_id'],
        #         'is_correct': not to_modify['is_correct']  # Flip
        #     })
        #     self.log(f"Modifying existing constraint: Image {to_modify['image_id']} <-> "
        #             f"Medoid {to_modify['medoid_id']} from "
        #             f"{'ML' if to_modify['is_correct'] else 'CL'} to "
        #             f"{'CL' if to_modify['is_correct'] else 'ML'}")
        #     num_constraints -= 1

        # approach 2: generate new constraints
        attempts = 0
        max_attempts = num_constraints * 10

        while len(feedback) < num_constraints and attempts < max_attempts:
            attempts += 1

            # Pick a random cluster
            cluster_id = random.choice(list(clusters.keys()))
            cluster_data = clusters[cluster_id]
            medoid_id = cluster_data['medoid']

            if not medoid_id:
                continue

            images = cluster_data['images']
            if len(images) < 2:
                continue

            # Pick a random image from the cluster (excluding medoid)
            available_images = [img for img in images if img != medoid_id]
            if not available_images:
                continue

            image_id = random.choice(available_images)

            # Skip if pair already exists
            if (image_id, medoid_id) in existing_pairs: # if feedback already present/created, then won't alter that
                continue

            # Randomly decide ML or CL
            is_correct = random.random() < 0.4

            feedback.append({
                'image_id': image_id,
                'medoid_id': medoid_id,
                'is_correct': is_correct
            })

            existing_pairs.add((image_id, medoid_id))

            constraint_type = "ML (must-link)" if is_correct else "CL (cannot-link)"
            self.log(f"Generated {constraint_type}: Image {image_id} <-> Medoid {medoid_id}")

        if len(feedback) < num_constraints:
            self.log(f"Could only generate {len(feedback)}/{num_constraints} constraints", "WARNING")

        return feedback

    def submit_feedback_and_recluster(self, feedback: List[Dict]) -> bool:
        """
        Submit feedback to database and trigger re-clustering
        Returns:
            True if successful, False otherwise
        """
        if not feedback:
            self.log("No feedback to submit", "WARNING")
            return False

        conn = self.get_db_connection()
        try:
            current_iter = self.get_current_iteration()
            next_iter = current_iter + 1

            with conn.cursor() as cur:
                # Insert feedback
                self.log(f"Inserting {len(feedback)} feedback entries for iteration {current_iter}")
                for fb in feedback:

                    cur.execute("""
                        SELECT FROM cluster_feedback
                        WHERE session_id = %s AND image_id = %s AND medoid_id = %s
                    """, (self.session_id, fb['image_id'], fb['medoid_id']))

                    existing_feedback = cur.fetchone()
                    if existing_feedback is not None:
                        self.log(f"Skipping inserting feedback for (image_id={fb['image_id']}, medoid_id={fb['medoid_id']}) - already exists")
                        continue

                    # # Delete existing feedback for this pair first to avoid conflicts
                    # cur.execute("""
                    #     DELETE FROM cluster_feedback
                    #     WHERE session_id = %s AND image_id = %s AND medoid_id = %s
                    # """, (self.session_id, fb['image_id'], fb['medoid_id']))

                    # Now insert the new/updated feedback
                    cur.execute("""
                        INSERT INTO cluster_feedback (session_id, iteration, image_id, medoid_id, is_correct)
                        VALUES (%s, %s, %s, %s, %s)
                    """, (
                        self.session_id,
                        current_iter,
                        fb['image_id'],
                        fb['medoid_id'],
                        fb['is_correct']
                    ))

                conn.commit()
                self.log(f"Feedback submitted successfully")

            # Now trigger re-clustering by calling the clustering function directly
            self.log(f"Triggering constrained clustering for iteration {next_iter}")
            success = self._run_constrained_clustering(next_iter)

            return success

        except Exception as e:
            conn.rollback()
            self.log(f"Error submitting feedback: {e}", "ERROR")
            import traceback
            traceback.print_exc()
            return False
        finally:
            conn.close()

    def _run_constrained_clustering(self, iteration: int) -> bool:
        """
        Run constrained clustering using the same logic as the backend
        """
        try:
            # Import clustering components
            import sys
            import os
            backend_path = os.path.join(os.path.dirname(__file__), '..')
            if backend_path not in sys.path:
                sys.path.insert(0, backend_path)

            from ReID.clustering.cluster_manager import ClusteringManager

            conn = self.get_db_connection()

            # Get all feedback (cumulative)
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT image_id, medoid_id, is_correct
                    FROM cluster_feedback
                    WHERE session_id = %s
                    ORDER BY iteration, id
                """, (self.session_id,))
                all_feedback = cur.fetchall()

                # Get id_to_idx mapping
                cur.execute("""
                    SELECT ui.id, ROW_NUMBER() OVER (ORDER BY ui.id) - 1 as idx
                    FROM uploaded_images ui
                    JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                    WHERE ui.session_id = %s AND ac.detection_confidence > 0
                    ORDER BY ui.id
                """, (self.session_id,))
                id_to_idx = {row[0]: row[1] for row in cur.fetchall()}

                # Get all image IDs in order
                cur.execute("""
                    SELECT ui.id
                    FROM uploaded_images ui
                    JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                    WHERE ui.session_id = %s AND ac.detection_confidence > 0
                    ORDER BY ui.id
                """, (self.session_id,))
                image_ids = [row[0] for row in cur.fetchall()]

            # Convert feedback to ML/CL pairs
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

            self.log(f"Converted feedback: {len(ml_pairs)} ML pairs, {len(cl_pairs)} CL pairs")

            # initialize ClusteringManager 
            cluster_mgr = ClusteringManager(
                session_id=self.session_id,
                db_connection=conn
            )

            # run refinement (returns labels)
            self.log("Running constrained clustering...")
            refined_labels = cluster_mgr.refine_clustering(
                ml_pairs=ml_pairs,
                cl_pairs=cl_pairs,
                eps=0.6,
                min_samples=2
            )

            # *******************************************************************************************
            # TEST-ONLY: Strict validation - ensure constraints are satisfied
            self.log("Validating constraints after clustering...")
            constraint_violated = False

            for img_idx, medoid_idx in ml_pairs:
                if refined_labels[img_idx] != refined_labels[medoid_idx]:
                    self.log(f"🚨 ML VIOLATION: indices {img_idx} and {medoid_idx} separated (clusters {refined_labels[img_idx]} vs {refined_labels[medoid_idx]})", "VIOLATION")
                    constraint_violated = True

            for img_idx, medoid_idx in cl_pairs:
                if refined_labels[img_idx] == refined_labels[medoid_idx] and refined_labels[img_idx] != -1:
                    self.log(f"🚨 CL VIOLATION: indices {img_idx} and {medoid_idx} together in cluster {refined_labels[img_idx]}", "VIOLATION")
                    constraint_violated = True

            if constraint_violated:
                self.log("Constraint violations detected - STOPPING TEST", "ERROR")
                conn.close()
                return False

            self.log("✅ All constraints satisfied")
            # *******************************************************************************************

            # compute medoids
            self.log("Computing medoids...")
            medoids = cluster_mgr.compute_medoids(refined_labels)

            # store results
            self.log(f"Storing results for iteration {iteration}...")
            cluster_mgr.store_clustering_results(iteration, refined_labels, image_ids, medoids)

            self.log(f"Constrained clustering completed for iteration {iteration}")
            conn.close()
            return True

        except Exception as e:
            self.log(f"Error running constrained clustering: {e}", "ERROR")
            import traceback
            traceback.print_exc()
            return False

    def check_violations(self, iteration: int) -> Dict:
        """
        Returns:
            {
                'cl_violations': [...],
                'ml_violations': [...],
                'total_violations': int
            }
        """
        conn = self.get_db_connection()
        try:
            with conn.cursor() as cur:
                # Get all feedback
                cur.execute("""
                    SELECT image_id, medoid_id, is_correct
                    FROM cluster_feedback
                    WHERE session_id = %s
                    ORDER BY iteration, id
                """, (self.session_id,))
                all_feedback = cur.fetchall()

                # Separate ML and CL pairs
                ml_pairs = [(img_id, med_id) for img_id, med_id, is_correct in all_feedback if is_correct]
                cl_pairs = [(img_id, med_id) for img_id, med_id, is_correct in all_feedback if not is_correct]

                # Get cluster assignments
                # (check how the outliers are being handled)
                cur.execute("""
                    SELECT cluster_label, image_id
                    FROM cluster_assignments
                    WHERE session_id = %s AND iteration = %s AND cluster_label >= 0
                      AND (is_outlier_suggestion = FALSE OR is_outlier_suggestion IS NULL)
                    ORDER BY cluster_label, image_id
                """, (self.session_id, iteration))

                # Build cluster structure
                clusters = defaultdict(list)
                img_to_cluster = {}
                for cluster_id, image_id in cur.fetchall():
                    clusters[cluster_id].append(image_id)
                    img_to_cluster[image_id] = cluster_id

            # Check CL violations 
            cl_violations = []
            for cluster_id, images in clusters.items():
                images_set = set(images)
                for img_a, img_b in cl_pairs:
                    if img_a in images_set and img_b in images_set:
                        violation = {
                            'type': 'CL_VIOLATION',
                            'cluster_id': cluster_id,
                            'image_a': img_a,
                            'image_b': img_b,
                            'iteration': iteration
                        }
                        cl_violations.append(violation)
                        self.violations_found.append(violation)
                        self.log(
                            f"🚨 CL VIOLATION: Images {img_a} and {img_b} are in same cluster {cluster_id} "
                            f"(iteration {iteration})",
                            "VIOLATION"
                        )

            # Check ML separation (ML pairs in different clusters) 
            ml_violations= []
            for img_a, img_b in ml_pairs:
                if img_a in img_to_cluster and img_b in img_to_cluster:
                    if img_to_cluster[img_a] != img_to_cluster[img_b]:
                        ml_violations.append({
                            'type': 'ML_VIOLATION',
                            'image_a': img_a,
                            'image_b': img_b,
                            'cluster_a': img_to_cluster[img_a],
                            'cluster_b': img_to_cluster[img_b],
                            'iteration': iteration
                        })
                        self.log(
                            f"🚨️  ML VIOLATION: Images {img_a} and {img_b} are in different clusters "
                            f"({img_to_cluster[img_a]} vs {img_to_cluster[img_b]}) - iteration {iteration}",
                            "VIOLATION"
                        )

            return {
                'cl_violations': cl_violations,
                'ml_violations': ml_violations,
                'total_violations': len(cl_violations) + len(ml_violations)
            }

        finally:
            conn.close()

    def run_automated_test(
        self,
        num_iterations: int,
        constraints_per_iter: int = 3,
        allow_modifications: bool = False
    ):
        """
        Run automated constraint testing for N iterations
        """
        print("\n" + "="*100)
        print(f"AUTOMATED ML/CL CONSTRAINT TESTING")
        print("="*100)
        print(f"Session ID: {self.session_id}")
        print(f"Iterations: {num_iterations}")
        print(f"Constraints per iteration: {constraints_per_iter}")
        print(f"Allow modifications: {allow_modifications}")
        print("="*100 + "\n")

        initial_iter = self.get_current_iteration()
        self.log(f"Starting automated test from iteration {initial_iter}")

        if initial_iter < 0:
            self.log("No initial clustering found. Please run initial clustering first.", "ERROR")
            return

        total_violations = 0

        for i in range(num_iterations):
            print(f"\n{'─'*100}")
            print(f"TEST ITERATION {i+1}/{num_iterations}")
            print(f"{'─'*100}\n")

            # Generate random feedback
            self.log(f"Generating {constraints_per_iter} random constraints...")
            feedback = self.generate_random_feedback(
                num_constraints=constraints_per_iter,
                allow_modifications=allow_modifications
            )

            if not feedback:
                self.log("No feedback generated. Skipping iteration.", "WARNING")
                continue

            # Submit and recluster
            success = self.submit_feedback_and_recluster(feedback)

            if not success:
                self.log("Re-clustering failed. Stopping test.", "ERROR")
                break

            # Wait a bit for clustering to complete
            time.sleep(2)

            # Check for violations
            current_iter = self.get_current_iteration()
            self.log(f"Checking violations for iteration {current_iter}...")
            results = self.check_violations(current_iter)

            total_violations += results['total_violations']

            print(f"\n📊 RESULTS FOR ITERATION {current_iter}:")
            print(f"  CL Violations: {len(results['cl_violations'])}")
            print(f"  ML Violations: {len(results['ml_violations'])}")

            if results['cl_violations']:
                print(f"\n  ❌ FOUND {len(results['cl_violations'])} CL VIOLATIONS:")
                for v in results['cl_violations']:
                    print(f"     - Cluster {v['cluster_id']}: Images {v['image_a']} and {v['image_b']}")
            else:
                print(f"  ✅ No CL violations")

            if results['ml_violations']:
                print(f"\n  ⚠️  {len(results['ml_violations'])} ML pairs separated (suboptimal but acceptable)")

        # Final report
        print(f"\n\n{'='*100}")
        print("FINAL TEST REPORT")
        print("="*100)
        print(f"Total iterations tested: {num_iterations}")
        print(f"Total CL violations found: {total_violations}")

        if total_violations == 0:
            print(f"\n✅ ✅ ✅  TEST PASSED  ✅ ✅ ✅")
            print(f"No constraint violations detected across all iterations!")
        else:
            print(f"\n❌ ❌ ❌  TEST FAILED  ❌ ❌ ❌")
            print(f"Constraint violations detected: {total_violations}")
            print(f"\nViolation details:")
            for v in self.violations_found:
                print(f"  - Iteration {v['iteration']}: Images {v['image_a']} and {v['image_b']} "
                      f"in cluster {v['cluster_id']}")

        print("="*100)

        # Save detailed log
        log_file = f"/aim-wc-webapp/temp_dev_storage/debugging_webapp/testing_automated_clustering_logs/constraint_test_{self.session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        with open(log_file, 'w') as f:
            f.write('\n'.join(self.test_log))
        print(f"\n ************ Detailed log saved to: {log_file} ****************\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Automated ML/CL Constraint Testing")
    parser.add_argument("session_id", help="Session ID to test")
    parser.add_argument("--iterations", type=int, default=5, help="Number of test iterations (default: 5)")
    parser.add_argument("--constraints-per-iter", type=int, default=3,
                       help="Number of constraints to add per iteration (default: 3)")
    parser.add_argument("--allow-modifications", action="store_true",
                       help="Allow modifying existing constraints (default: False)")
    parser.add_argument("--verbose", action="store_true",
                       help="Verbose output (default: False)")

    args = parser.parse_args()

    try:
        tester = AutomatedConstraintTester(
            session_id=args.session_id,
            verbose=args.verbose
        )

        tester.run_automated_test(
            num_iterations=args.iterations,
            constraints_per_iter=args.constraints_per_iter,
            allow_modifications=args.allow_modifications
        )

    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
