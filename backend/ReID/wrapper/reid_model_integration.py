import os
import json
from typing import List, Dict, Any, Optional
from PIL import Image
from tqdm import tqdm

from Common.shared_utils import logger, get_db_connection, UPLOAD_DIR
from .Megadetector_wrapper import MegaDetectorWrapper
from .Megadescriptor_wrapper import MegaDescriptorWrapper
from .MiewIDWrapper import MiewIDWrapper
from .FlankClassifierWrapper import FlankClassifierWrapper

# The flank classifier is trained on WII tiger data only, so it is gated on the
# species name. Not species_code: that is lazily backfilled with name[:3].upper(),
# which collides tiger ('pant_tigr') and leopard ('pant_pard-...') on "PAN".
FLANK_SPECIES_NAME = "pant_tigr"

# DEBUG: Custom debug output
DEBUG_FILE = "/aim-wc-webapp/temp_dev_storage/debugging_webapp/2611.txt"
def debug_log(msg):
    with open(DEBUG_FILE, "a") as f:
        f.write(f"********** reid_model_integration.py **********\n")
        f.write(f"{msg}\n")
        f.write(f"***********************************************\n\n")

class ReIDPipeline:
    def __init__(self, megadetector: MegaDetectorWrapper = None, feature_extractor = None, model_type: str = "miewid"):
        self.detector = megadetector or MegaDetectorWrapper()
        self.model_type = model_type
        
        # Initialize appropriate feature extractor based on model type
        if feature_extractor is not None:
            self.descriptor = feature_extractor
        elif model_type == "miewid":
            logger.info("Initializing MiewID feature extractor")
            self.descriptor = MiewIDWrapper()
        else:
            logger.info("Initializing MegaDescriptor feature extractor")
            self.descriptor = MegaDescriptorWrapper()
        
    def process_uploaded_images(self, session_id: str, upload_dir: str):
        """Process all uploaded images for a session"""
        session_dir = os.path.join(upload_dir, "reid", session_id)
        crops_dir = os.path.join(session_dir, "crops")
        os.makedirs(crops_dir, exist_ok=True)
        
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                # Get session info
                cur.execute(
                    "SELECT species_id, query_pre_cropped, gallery_pre_cropped FROM reid_sessions WHERE id = %s",
                    (session_id,)
                )
                session_info = cur.fetchone()
                if not session_info:
                    logger.error(f"Session {session_id} not found")
                    return
                    
                species_id, query_pre_cropped, gallery_pre_cropped = session_info
                
                # Get uploaded images
                cur.execute(
                    "SELECT id, image_path, image_type, is_pre_cropped FROM uploaded_images WHERE session_id = %s",
                    (session_id,)
                )
                images = cur.fetchall()
                
                total = len(images)
                for idx, (img_id, img_path, img_type, is_pre_cropped) in enumerate(images):
                    full_path = os.path.join(session_dir, img_path)
                    
                    if is_pre_cropped:
                        # Handle pre-cropped images
                        self._process_precropped_image(cur, img_id, full_path, img_type, crops_dir, species_id)
                    else:
                        # Detect and crop
                        self._detect_and_crop_image(cur, img_id, full_path, img_type, crops_dir, species_id)
                    
                    # Update progress
                    progress = int(((idx + 1) / total) * 50)
                    cur.execute(
                        "UPDATE reid_sessions SET progress_percentage = %s WHERE id = %s",
                        (progress, session_id)
                    )
                    conn.commit()
        finally:
            if conn:
                conn.close()
                
    def _process_precropped_image(self, cur, img_id: int, img_path: str, img_type: str, crops_dir: str, species_id: int):
        """Handle pre-cropped images"""
        img = Image.open(img_path)
        if img.mode == 'RGBA':
            logger.info("img mode is RGBA, converting and saving to RGB")
            img = img.convert('RGB')
            img.save(img_path, 'JPEG')
        
        width, height = img.size
        
        crop_coords = {"x": 0, "y": 0, "width": width, "height": height, "confidence": 1.0}
        crop_filename = f"{img_type}_{img_id}_1.jpg"
        crop_path = os.path.join(crops_dir, crop_filename)
        
        # Copy image to crops
        img.save(crop_path)
        
        # animal_id was filled only for gallery images by the old matching mode; NULL for clustering
        animal_id = None
        
        # Store in database
        cur.execute(
            """INSERT INTO animal_crops 
               (uploaded_image_id, crop_coordinates, animal_sequence, animal_id, 
                detection_confidence, cropped_image_path)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (img_id, json.dumps(crop_coords), 1, animal_id, 1.0, f"crops/{crop_filename}")
        )
        
    def _detect_and_crop_image(self, cur, img_id: int, img_path: str, img_type: str, crops_dir: str, species_id: int):
        """Detect animals and create crops"""
        try:
            detections = self.detector.detect_animals(img_path)
            detections = self.detector.filter_detections(detections)  # Filter for animals only
        except Exception as e:
            logger.warning(f"Detection failed for {img_path}: {str(e)}")
            detections = []
        
        if not detections:
            logger.warning(f"No animals detected in {img_path}")
            # Create placeholder entry for images with no detections
            self._create_no_detection_entry(cur, img_id, img_path, img_type, crops_dir, species_id)
            return
            
        
        img = Image.open(img_path)
        # if img.mode == 'RGBA':
        #     img = img.convert('RGB')
        
        for seq, detection in enumerate(detections, 1):
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            # Get crop coordinates
            crop_coords = self.detector.get_crop_coordinates(bbox, img.size[::-1])  # PIL size is (width, height)
            
            # Crop image
            cropped = img.crop((crop_coords['x_min'], crop_coords['y_min'], 
                               crop_coords['x_max'], crop_coords['y_max']))
            
            # Save crop
            crop_filename = f"{img_type}_{img_id}_{seq}.jpg"
            crop_path = os.path.join(crops_dir, crop_filename)
            cropped.save(crop_path)
            
            # animal_id was filled only for gallery images by the old matching mode; NULL for clustering
            animal_id = None
            
            # Store crop info
            crop_data = {
                "x": bbox[0], "y": bbox[1], "width": bbox[2], "height": bbox[3],
                "confidence": confidence
            }
            
            cur.execute(
                """INSERT INTO animal_crops 
                   (uploaded_image_id, crop_coordinates, animal_sequence, animal_id,
                    detection_confidence, cropped_image_path)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (img_id, json.dumps(crop_data), seq, animal_id, confidence, f"crops/{crop_filename}")
            )
    
    def _create_no_detection_entry(self, cur, img_id: int, img_path: str, img_type: str, crops_dir: str, species_id: int):
        """Create entry for images where no animals were detected"""
        try:
            img = Image.open(img_path)
            if img.mode == 'RGBA':
                logger.info("img mode is RGBA, converting and saving to RGB")
                img = img.convert('RGB')
                img.save(img_path, 'JPEG')
            width, height = img.size
        except Exception as e:
            logger.error(f"Failed to process no-detection image {img_path}: {str(e)}")
            return
        
        # Copy original image to crops directory as placeholder
        crop_filename = f"{img_type}_{img_id}_no_detection.jpg"
        crop_path = os.path.join(crops_dir, crop_filename)
        img.save(crop_path)
        
        # Create crop coordinates that cover the whole image
        crop_coords = {"x": 0, "y": 0, "width": width, "height": height, "confidence": 0.0}
        
        # animal_id was filled only for gallery images by the old matching mode; NULL for clustering
        animal_id = None
        
        # Store in database with special marker
        cur.execute(
            """INSERT INTO animal_crops 
               (uploaded_image_id, crop_coordinates, animal_sequence, animal_id,
                detection_confidence, cropped_image_path)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (img_id, json.dumps(crop_coords), 0, animal_id, 0.0, f"crops/{crop_filename}")
        )
            
    def classify_flanks(self, session_id: str, batch_size: int = 32):
        """
        Predict left/right flank for each crop in the session and store it on
        animal_crops.

        Tiger-only: the classifier is trained on WII tiger data, so other species
        are skipped and their crops keep flank = NULL (treated as neutral later).

        Failures here are logged but never abort the pipeline - an unclassified
        crop just falls back to the previous, flank-agnostic behaviour.
        """
        conn = get_db_connection()
        session_dir = os.path.join(UPLOAD_DIR, "reid", session_id)

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT c.name FROM reid_sessions r
                       JOIN classes c ON r.species_id = c.id
                       WHERE r.id = %s""",
                    (session_id,)
                )
                row = cur.fetchone()
                if not row:
                    logger.error(f"Session {session_id} not found - skipping flank classification")
                    return

                species_name = row[0]
                if species_name != FLANK_SPECIES_NAME:
                    logger.info(
                        f"Species '{species_name}' is not '{FLANK_SPECIES_NAME}' - "
                        f"skipping flank classification for session {session_id}"
                    )
                    return

                # Same filter as extract_features_and_cluster: no-detection
                # placeholders (confidence 0) are whole uncropped images and are
                # excluded from clustering anyway.
                cur.execute(
                    """SELECT ac.id, ac.cropped_image_path
                       FROM animal_crops ac
                       JOIN uploaded_images ui ON ac.uploaded_image_id = ui.id
                       WHERE ui.session_id = %s AND ac.detection_confidence > 0
                       ORDER BY ac.id""",
                    (session_id,)
                )
                crop_rows = cur.fetchall()

                if not crop_rows:
                    logger.warning(f"No crops with detections for session {session_id} - nothing to classify")
                    return

                crop_ids = [r[0] for r in crop_rows]
                crop_paths = [os.path.join(session_dir, r[1]) for r in crop_rows]

                logger.info(f"Classifying flank for {len(crop_paths)} crops in session {session_id}")
                classifier = FlankClassifierWrapper()
                results = classifier.classify(crop_paths, batch_size=batch_size)

                for crop_id, (label, confidence) in zip(crop_ids, results):
                    cur.execute(
                        "UPDATE animal_crops SET flank = %s, flank_confidence = %s WHERE id = %s",
                        (label, confidence, crop_id)
                    )
                conn.commit()

                counts = {"left": 0, "right": 0, "unclassified": 0}
                for label, _ in results:
                    counts[label if label in counts else "unclassified"] += 1
                logger.info(
                    f"Flank classification stored for session {session_id}: "
                    f"{counts['left']} left, {counts['right']} right, "
                    f"{counts['unclassified']} unclassified"
                )

        except Exception as e:
            logger.error(f"Flank classification failed for session {session_id}: {e}", exc_info=True)
            logger.error("Continuing without flank labels - clustering will behave as before")
            try:
                conn.rollback()
            except Exception:
                pass
        finally:
            if conn:
                conn.close()

    def extract_features_and_cluster(self, session_id: str, batch_size: int = 16, eps: float = 0.3, min_samples: int = 4):
        """
        Extract features and perform initial DBSCAN clustering for clustering mode

        Args:
            session_id: Session identifier
            batch_size: Batch size for feature extraction
            eps: DBSCAN epsilon parameter
            min_samples: DBSCAN min_samples parameter
        """
        conn = get_db_connection()
        session_dir = os.path.join(UPLOAD_DIR, "reid", session_id)

        try:
            with conn.cursor() as cur:
                # Get ALL uploaded images (no query/gallery distinction in clustering mode)
                # We only process crops with detections (confidence > 0)
                cur.execute("""
                    SELECT ui.id, ac.cropped_image_path, ac.flank
                    FROM uploaded_images ui
                    JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                    WHERE ui.session_id = %s AND ac.detection_confidence > 0
                    ORDER BY ui.id
                """, (session_id,))
                image_data = cur.fetchall()

                if not image_data:
                    logger.error(f"No images with detections found for session {session_id}")
                    cur.execute("""
                        UPDATE reid_sessions
                        SET processing_status = 'failed', progress_percentage = 100
                        WHERE id = %s
                    """, (session_id,))
                    conn.commit()
                    return

                # Extract features
                image_ids = [row[0] for row in image_data]
                image_paths = [os.path.join(session_dir, row[1]) for row in image_data]
                # Same ORDER BY as image_ids, so index i lines up across
                # features / image_ids / flanks / distance matrix / labels
                flanks = [row[2] for row in image_data]

                logger.info(f"Extracting features for {len(image_paths)} images in clustering mode")
                features = self.descriptor.extract_features(image_paths, batch_size)

                # Ensure features are 2D
                if len(features.shape) == 1:
                    features = features.reshape(1, -1)

                logger.info(f"Features extracted, shape: {features.shape}")

                # Run initial clustering
                from ReID.clustering.cluster_manager import ClusteringManager
                cluster_mgr = ClusteringManager(session_id, conn)
                labels, jaccard_distance_matrix = cluster_mgr.initial_clustering(
                    features, eps=eps, min_samples=min_samples, flanks=flanks
                )

                # Compute medoids
                medoids = cluster_mgr.compute_medoids(labels)

                # Store clustering results (iteration 0)
                cluster_mgr.store_clustering_results(
                    iteration=0,
                    labels=labels,
                    image_ids=image_ids,
                    medoids=medoids
                )

                # Update session status
                cur.execute("""
                    UPDATE reid_sessions
                    SET processing_status = 'completed', progress_percentage = 100
                    WHERE id = %s
                """, (session_id,))
                conn.commit()

                logger.info(f"Clustering complete for session {session_id}: {len(set(labels)) - (1 if -1 in labels else 0)} clusters")

        except Exception as e:
            logger.error(f"Error in clustering pipeline: {str(e)}", exc_info=True)
            if conn:
                try:
                    with conn.cursor() as cur:
                        cur.execute("""
                            UPDATE reid_sessions
                            SET processing_status = 'failed'
                            WHERE id = %s
                        """, (session_id,))
                        conn.commit()
                except:
                    pass
            raise
        finally:
            if conn:
                conn.close()

    def run_complete_pipeline(self, session_id: str, user_id: int):
        """Run the complete ReID pipeline"""
        logger.info(f"Starting ReID pipeline for session {session_id} with model type: {self.model_type}")

        try:
            # Update status and check clustering mode
            conn = get_db_connection()
            with conn.cursor() as cur:
                # Check clustering mode
                cur.execute("SELECT clustering_mode FROM reid_sessions WHERE id = %s", (session_id,))
                result = cur.fetchone()
                is_clustering = result[0] if result else False

                cur.execute(
                    "UPDATE reid_sessions SET processing_status = 'processing' WHERE id = %s",
                    (session_id,)
                )
                conn.commit()
            conn.close()

            # Process images (detection + cropping)
            self.process_uploaded_images(session_id, UPLOAD_DIR)

            # Predict left/right flank per crop (tiger sessions only)
            self.classify_flanks(session_id)

            if is_clustering:
                # NEW: Clustering pipeline
                logger.info(f"Running clustering pipeline for session {session_id}")
                self.extract_features_and_cluster(session_id)
            else:
                # The old matching pipeline was removed (2026-11). Upload refuses matching sessions,
                # so this is reached only by a session created some other way.
                raise ValueError("Matching mode is not available")

            logger.info(f"Completed ReID pipeline for session {session_id}")

        except Exception as e:
            logger.error(f"Problem in loading the pipeline : {e}")
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE reid_sessions SET processing_status = 'failed' WHERE id = %s",
                    (session_id,)
                )
                conn.commit()
            conn.close()