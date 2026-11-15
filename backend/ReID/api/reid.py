import os
import uuid
import zipfile
import tarfile
import shutil
import json
from typing import List, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, BackgroundTasks, Query, Form
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel


import io
import cv2
import numpy as np
import networkx as nx
from datetime import datetime

from Common.shared_utils import logger, UPLOAD_DIR, get_db_connection, REID_UPLOAD_DIR 

from Common.api.auth import get_current_user
from ReID.wrapper.reid_model_integration import ReIDPipeline
from ReID.auto_truncate_utils import truncate_previous_reid_data

# DEBUG: Custom debug output
DEBUG_FILE = "/aim-wc-webapp/temp_dev_storage/debugging_webapp/2611.txt"
def debug_log(msg):
    with open(DEBUG_FILE, "a") as f:
        f.write(f"********** reid.py **********\n")
        f.write(f"{msg}\n")
        f.write(f"*****************************\n\n")

router = APIRouter()

MAX_FILE_SIZE = 1 * 1024 * 1024 * 1024  # 1 GB , to limit the file size upload

# Letter the image downloads append to a cluster's folder (Tiger_<n>_L/) and representative file
# prefix (Tiger_<n>_L_<file>), from the computed medoid's flank: the flank the suggestion filter
# and the merge view already treat as the cluster's. NULL flank -> no suffix.
FLANK_LETTER = {"left": "L", "right": "R"}

# Labels a finalised cluster may carry in finalized_clusters.gender (POST /cluster-gender); NULL = not set
CLUSTER_GENDERS = ["Male", "Female", "Lactating Female", "Cub", "Unknown"]

# Letter after the cluster number in download names (Tiger_<n>_<G>_<L|R>), from finalized_clusters.gender;
# no gender (unset, or cluster not finalised) -> no letter
GENDER_LETTER = {"Male": "M", "Female": "F", "Lactating Female": "L", "Cub": "C", "Unknown": "U"}

# Pipeline will be initialized per session with appropriate model

def run_reid_pipeline_with_model(session_id: str, user_id: int, model_type: str):
    """Initialize and run ReID pipeline with specified model"""
    try:
        logger.info(f"Initializing ReID pipeline with model: {model_type}")
        pipeline = ReIDPipeline(model_type=model_type)
        pipeline.run_complete_pipeline(session_id, user_id)
    except Exception as e:
        logger.error(f"Pipeline execution failed for session {session_id}: {str(e)}")
        # Update session status to failed
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE reid_sessions SET processing_status = 'failed' WHERE id = %s",
                    (session_id,)
                )
                conn.commit()
        except:
            pass
        finally:
            if conn:
                conn.close()
        raise

def create_session_folder(session_id: str) -> str:
    """Create folder structure for session with separate query/gallery directories"""
    folder_path = os.path.join(UPLOAD_DIR, "reid", session_id)
    os.makedirs(os.path.join(folder_path, "originals", "query"), exist_ok=True)
    os.makedirs(os.path.join(folder_path, "originals", "gallery"), exist_ok=True)
    os.makedirs(os.path.join(folder_path, "crops"), exist_ok=True)
    return folder_path

def extract_archive(file: UploadFile, extract_to: str) -> List[str]:
    """Extract images from archive"""
    temp_file = os.path.join(extract_to, file.filename)
    
    with open(temp_file, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    extracted_files = []
    
    if file.filename.lower().endswith('.zip'):
        with zipfile.ZipFile(temp_file, 'r') as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    if '__MACOSX' not in info.filename and not info.filename.startswith('._'):
                        zf.extract(info, extract_to)
                        extracted_files.append(os.path.basename(info.filename))
    
    elif file.filename.lower().endswith(('.tar', '.tar.gz', '.tgz')):
        mode = 'r:gz' if file.filename.lower().endswith(('.gz', '.tgz')) else 'r'
        with tarfile.open(temp_file, mode) as tf:
            for member in tf.getmembers():
                if member.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    if '__MACOSX' not in member.name and not os.path.basename(member.name).startswith('._'):
                        tf.extract(member, extract_to)
                        extracted_files.append(os.path.basename(member.name))
    
    os.remove(temp_file)
    
    # Flatten directory structure
    for filename in extracted_files:
        for root, dirs, files in os.walk(extract_to):
            if filename in files and root != extract_to:
                src = os.path.join(root, filename)
                dst = os.path.join(extract_to, filename)
                if src != dst:
                    shutil.move(src, dst)
    
    # Clean empty directories
    for root, dirs, files in os.walk(extract_to, topdown=False):
        if root != extract_to and not os.listdir(root):
            os.rmdir(root)
    
    return extracted_files


@router.get("/species")
async def get_species_list(user_id: int = Depends(get_current_user)):
    """Get available species"""
    conn = get_db_connection()
    with conn.cursor() as cur:
        allowed_species = ['pant_tigr', 'pant_pard-Panthera pardus']
        cur.execute("SELECT id, name FROM classes WHERE name = ANY(%s) ORDER BY name",
            (allowed_species,) 
        )
        return {"species": [{"id": row[0], "name": row[1]} for row in cur.fetchall()]}

@router.get("/global-gallery-status/{species_id}")
async def check_global_gallery(species_id: int, user_id: int = Depends(get_current_user)):
    """Check global gallery availability"""
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM gallery_images WHERE species_id = %s AND is_global = true",
            (species_id,)
        )
        count = cur.fetchone()[0]
        return {"has_global_gallery": count > 0, "gallery_size": count}


# def validate_file_size(file: UploadFile):
#     if not file:
#         return True
    
#     # Get file size by seeking to end
#     file.file.seek(0, 2)  # Seek to end
#     file_size = file.file.tell()
#     file.file.seek(0)  # Reset to beginning
    
#     return file_size <= MAX_FILE_SIZE

# # Add this validation after the existing format validation
# if not validate_file_size(query_set):
#     raise HTTPException(
#         status_code=400, 
#         detail="Query set file exceeds the 1GB size limit"
#     )

# if gallery_set and not validate_file_size(gallery_set):
#     raise HTTPException(
#         status_code=400, 
#         detail="Gallery set file exceeds the 1GB size limit"
#     )




@router.post("/upload")
async def upload_reid_images(
    background_tasks: BackgroundTasks,
    species_id: int = Form(...),
    use_global_gallery: bool = Form(False),
    query_set: UploadFile = File(...),
    gallery_set: Optional[UploadFile] = File(None),
    query_pre_cropped: bool = Form(False),
    gallery_pre_cropped: bool = Form(False),
    clear_previous: bool = Form(False),
    consent: bool = Form(True),
    feature_model: str = Form("megadescriptor"),  # New parameter for model selection, check ..
    clustering_mode: bool = Form(False), 
    user_id: int = Depends(get_current_user)
):
    """Upload ReID images"""

    logger.info(f"Upload request - Species: {species_id}, Use global: {use_global_gallery}, Model: {feature_model}, Clustering: {clustering_mode}")

    # Validate model choice
    if feature_model not in ["megadescriptor", "miewid"]:
        raise HTTPException(status_code=400, detail="Invalid feature model. Must be 'megadescriptor' or 'miewid'")

    # Validation - gallery not required for clustering mode
    if not clustering_mode and not use_global_gallery and not gallery_set:
        raise HTTPException(status_code=400, detail="Gallery set required when not using global gallery in matching mode")

    def validate_file_size(file: UploadFile):
        if not file:
            return True
        
        # Get file size by seeking to end
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to beginning
        
        return file_size <= MAX_FILE_SIZE

    # Add this validation after the existing format validation
    if not validate_file_size(query_set):
        raise HTTPException(
            status_code=400, 
            detail="Query set file exceeds the 1GB size limit"
        )

    if gallery_set and not validate_file_size(gallery_set):
        raise HTTPException(
            status_code=400, 
            detail="Gallery set file exceeds the 1GB size limit"
        )


    
    # Check if global gallery exists when requested
    if use_global_gallery:
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM gallery_images WHERE species_id = %s AND is_global = true",
                    (species_id,)
                )
                count = cur.fetchone()[0]
                if count == 0:
                    raise HTTPException(
                        status_code=400, 
                        detail="No global gallery available for this species. Please upload your own gallery set."
                    )
                logger.info(f"Found {count} global gallery images for species {species_id}")
        except Exception as e:
            logger.error(f"Error checking global gallery: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
        finally:
            conn.close()
    
    if clear_previous:
        try:
            truncate_previous_reid_data(user_id=user_id, remove_files=True)
        except Exception as e:
            logger.error(f"Error clearing previous data: {str(e)}")
    
    # Create session
    session_id = str(uuid.uuid4())
    logger.info(f"Creating session {session_id}")
    
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO reid_sessions
                   (id, user_id, species_id, use_global_gallery, query_pre_cropped,
                    gallery_pre_cropped, consent, processing_status, feature_model, clustering_mode)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, 'uploading', %s, %s)""",
                (session_id, user_id, species_id, use_global_gallery,
                 query_pre_cropped, gallery_pre_cropped, consent, feature_model, clustering_mode)
            )
            conn.commit()
    except Exception as e:
        logger.error(f"Error creating session: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        conn.close()
    
    # Extract files
    try:
        folder_path = create_session_folder(session_id)
        query_originals_path = os.path.join(folder_path, "originals", "query")
        gallery_originals_path = os.path.join(folder_path, "originals", "gallery")
        
        logger.info(f"Extracting query set: {query_set.filename}")
        query_files = extract_archive(query_set, query_originals_path)
        if not query_files:
            raise HTTPException(status_code=400, detail="No images found in query archive")
        logger.info(f"Extracted {len(query_files)} query images")
        
        gallery_files = []
        if gallery_set:
            logger.info(f"Extracting gallery set: {gallery_set.filename}")
            gallery_files = extract_archive(gallery_set, gallery_originals_path)
            if not gallery_files:
                raise HTTPException(status_code=400, detail="No images found in gallery archive")
            logger.info(f"Extracted {len(gallery_files)} gallery images")
        
        # Store image records
        conn = get_db_connection()
        try:
            with conn.cursor() as cur:
                # Store query images
                for qf in query_files:
                    cur.execute(
                        """INSERT INTO uploaded_images 
                           (session_id, image_path, image_type, user_id, species_id, is_pre_cropped) 
                           VALUES (%s, %s, 'query', %s, %s, %s)""",
                        (session_id, f"originals/query/{qf}", user_id, species_id, query_pre_cropped)
                    )
                
                # Store gallery images
                for gf in gallery_files:
                    cur.execute(
                        """INSERT INTO uploaded_images 
                           (session_id, image_path, image_type, user_id, species_id, is_pre_cropped, is_global) 
                           VALUES (%s, %s, 'gallery', %s, %s, %s, %s)""",
                        (session_id, f"originals/gallery/{gf}", user_id, species_id, gallery_pre_cropped, consent)
                    )
                
                conn.commit()
                logger.info("Stored image records in database")
        except Exception as e:
            logger.error(f"Error storing image records: {str(e)}")
            raise
        finally:
            conn.close()
        
        # Process in background
        logger.info(f"Starting background processing with {feature_model} model")
        background_tasks.add_task(run_reid_pipeline_with_model, session_id, user_id, feature_model)
        
        return {"session_id": session_id, "message": "Upload successful, processing started"}
        
    except Exception as e:
        logger.error(f"Error during upload processing: {str(e)}", exc_info=True)
        
        # Clean up on error
        try:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute("DELETE FROM uploaded_images WHERE session_id = %s", (session_id,))
                cur.execute("DELETE FROM reid_sessions WHERE id = %s", (session_id,))
                conn.commit()
            conn.close()
        except:
            pass
            
        # Remove files
        try:
            folder_path = os.path.join(UPLOAD_DIR, "reid", session_id)
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path)
        except:
            pass
            
        if isinstance(e, HTTPException):
            raise
        else:
            raise HTTPException(status_code=500, detail=f"Upload processing error: {str(e)}")

@router.get("/results/{session_id}")
async def get_results(session_id: str, user_id: int = Depends(get_current_user)):
    """Get ReID results - detects mode (clustering vs matching) and returns appropriate results"""
    conn = get_db_connection()
    with conn.cursor() as cur:
        # Check session and detect mode
        cur.execute(
            "SELECT processing_status, progress_percentage, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
            (session_id, user_id)
        )
        session_data = cur.fetchone()
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

        status, progress, is_clustering = session_data

        # If clustering mode, return clustering results
        if is_clustering:
            if status != 'completed':
                return {
                    "session_id": session_id,
                    "processing_status": status,
                    "progress_percentage": progress or 0,
                    "clustering_mode": True,
                    "clusters": []
                }

            # Get latest iteration
            cur.execute("""
                SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s
            """, (session_id,))
            latest_iteration = cur.fetchone()[0]

            if latest_iteration is None:
                return {
                    "session_id": session_id,
                    "processing_status": status,
                    "progress_percentage": progress,
                    "clustering_mode": True,
                    "iteration": 0,
                    "clusters": []
                }

            # Get cluster assignments for latest iteration with similarities
            # Include both regular members AND outlier suggestions
            cur.execute("""
                SELECT ca.cluster_label, ca.image_id, ca.is_medoid,
                       ac.cropped_image_path, ca.similarity_to_medoid,
                       ca.is_outlier_suggestion, ca.suggested_for_cluster,
                       ui.image_path, ac.crop_coordinates
                FROM cluster_assignments ca
                JOIN uploaded_images ui ON ca.image_id = ui.id
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ca.session_id = %s AND ca.iteration = %s
                  AND (ca.cluster_label >= 0 OR ca.is_outlier_suggestion = TRUE)
                ORDER BY
                    COALESCE(ca.suggested_for_cluster, ca.cluster_label),
                    ca.is_medoid DESC,
                    ca.is_outlier_suggestion ASC,
                    ca.similarity_to_medoid DESC NULLS LAST
            """, (session_id, latest_iteration))

            rows = cur.fetchall()

            # Group by cluster
            clusters = {}
            for (cluster_label, image_id, is_medoid, image_path, similarity, is_outlier_suggestion,
                 suggested_for_cluster, original_image_path, crop_box) in rows:
                # Determine which cluster this belongs to
                effective_cluster = suggested_for_cluster if is_outlier_suggestion else cluster_label

                if effective_cluster not in clusters:
                    clusters[effective_cluster] = {
                        "cluster_id": effective_cluster,
                        "medoid_image_id": None,
                        "medoid_image_path": None,
                        "images": []
                    }

                if is_medoid:
                    clusters[effective_cluster]["medoid_image_id"] = image_id
                    clusters[effective_cluster]["medoid_image_path"] = image_path

                # Add image with similarity score and outlier flag
                image_data = {
                    "image_id": image_id,
                    "image_path": image_path,                    # crop, shown in the grid
                    "original_image_path": original_image_path,  # full frame, shown in the compare dialog
                    "crop_box": crop_box                         # {x, y, width, height} in full-frame pixels; the dialog opens zoomed on it
                }
                if similarity is not None:
                    image_data["similarity_to_medoid"] = similarity
                if is_outlier_suggestion:
                    image_data["is_outlier_suggestion"] = True

                clusters[effective_cluster]["images"].append(image_data)

            clusters = {k:v for k, v in clusters.items() if len(v['images']) > 1} # filtering out potential clusters with just one image

            # Visual representative per cluster (the user's choice while valid, else the medoid) and,
            # per member, whether it may be chosen: in the medoid's must-link component.
            reps, ml_component = _representatives(cur, session_id, latest_iteration)
            finalized = _finalized_labels(cur, session_id)
            for cluster in clusters.values():
                medoid_id = cluster["medoid_image_id"]
                rep = reps.get(cluster["cluster_id"])
                cluster["representative_image_id"] = rep["shown"] if rep else medoid_id
                cluster["representative_is_custom"] = bool(rep and rep["custom"])
                cluster["is_finalized"] = cluster["cluster_id"] in finalized
                cluster["gender"] = finalized.get(cluster["cluster_id"])
                medoid_comp = ml_component.get(medoid_id)
                for img in cluster["images"]:
                    img["ml_with_medoid"] = (not img.get("is_outlier_suggestion", False)
                                             and medoid_comp is not None
                                             and ml_component.get(img["image_id"]) == medoid_comp)

            # Cluster numbers are stable across iterations (stabilise_labels: kept numbers come
            # first, fresh ones are higher), so number order is the display order.
            clusters_list = sorted(clusters.values(), key=lambda c: c['cluster_id'])

            # Calculate summary statistics
            total_clusters = len(clusters)

            # Count total unique images (excluding outlier suggestion duplicates)
            images_in_clusters = set()
            for cluster in clusters_list:
                for img in cluster['images']:
                    if not img.get('is_outlier_suggestion', False):
                        images_in_clusters.add(img['image_id'])

            total_images_in_clusters = len(images_in_clusters)

            # Query total images with detections
            cur.execute("""
                SELECT COUNT(DISTINCT ui.id)
                FROM uploaded_images ui
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ui.session_id = %s AND ac.detection_confidence > 0
            """, (session_id,))
            total_images = cur.fetchone()[0]

            total_outliers = total_images - total_images_in_clusters

            return {
                "session_id": session_id,
                "processing_status": status,
                "progress_percentage": progress,
                "clustering_mode": True,
                "iteration": latest_iteration,
                "clusters": clusters_list,
                "summary": {
                    "total_clusters": total_clusters,
                    "total_images": total_images,
                    "total_outliers": total_outliers,
                    "images_in_clusters": total_images_in_clusters,
                    "finalized_clusters": sum(1 for c in clusters_list if c["is_finalized"])
                }
            }

        # Otherwise, return matching mode results
        if status != 'completed':
            return {
                "session_id": session_id,
                "processing_status": status,
                "progress_percentage": progress or 0,
                "results": []
            }

        # Get results - use LEFT JOIN to include queries without matches
        cur.execute(
            """
            SELECT q.id, qac.cropped_image_path, qui.image_path,
                   m.rank, m.score, gac.cropped_image_path, g.animal_id, gui.image_path, g.id, g.session_id
            FROM query_images q
            JOIN animal_crops qac ON q.animal_crop_id = qac.id
            JOIN uploaded_images qui ON qac.uploaded_image_id = qui.id
            LEFT JOIN matches m ON q.id = m.query_image_id
            LEFT JOIN gallery_images g ON m.gallery_image_id = g.id
            LEFT JOIN animal_crops gac ON g.animal_crop_id = gac.id
            LEFT JOIN uploaded_images gui ON gac.uploaded_image_id = gui.id
            WHERE q.session_id = %s
            ORDER BY q.id, m.rank
            """,
            (session_id,)
        )

        # Group by query
        results = {}
        for row in cur.fetchall():
            q_id, q_crop, q_orig, rank, score, g_crop, animal_id, g_orig, g_id, g_session_id = row

            if q_id not in results:
                results[q_id] = {
                    "query_image": q_crop,
                    "query_image_id": q_id,
                    "original_image_path": q_orig,
                    "matches": []
                }

            # Only add match if it exists (handles LEFT JOIN NULLs)
            if rank is not None and score is not None:
                results[q_id]["matches"].append({
                    "image_path": g_crop,
                    "id": animal_id,
                    "gallery_image_id": g_id,
                    "score": score,
                    "original_image_path": g_orig,
                    "session_id": g_session_id
                })

        return {
            "session_id": session_id,
            "processing_status": "completed",
            "progress_percentage": 100,
            "results": list(results.values())
        }

@router.get("/sessions")
async def get_sessions(user_id: int = Depends(get_current_user)):
    """Get user sessions"""
    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.id, r.created_at, c.name, r.processing_status, r.progress_percentage,
                   r.use_global_gallery, r.feature_model,
                   (SELECT COUNT(*) FROM uploaded_images WHERE session_id = r.id AND image_type = 'query') as query_count,
                   (SELECT COUNT(*) FROM uploaded_images WHERE session_id = r.id AND image_type = 'gallery') as gallery_count
            FROM reid_sessions r
            JOIN classes c ON r.species_id = c.id
            WHERE r.user_id = %s
            ORDER BY r.created_at DESC
            """,
            (user_id,)
        )
        
        sessions = []
        for row in cur.fetchall():
            sessions.append({
                "id": row[0],
                "created_at": row[1].strftime("%Y-%m-%d %H:%M:%S"),
                "species_name": row[2],
                "processing_status": row[3],
                "progress_percentage": row[4] or 0,
                "use_global_gallery": row[5],
                "feature_model": row[6] or "megadescriptor",  # Default fallback for old sessions
                "query_count": row[7],
                "gallery_count": row[8]
            })
        
        return {"sessions": sessions}


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, user_id: int = Depends(get_current_user)):
   """Delete a session"""
   conn = get_db_connection()
   with conn.cursor() as cur:
       # Verify ownership
       cur.execute("SELECT id FROM reid_sessions WHERE id = %s AND user_id = %s", (session_id, user_id))
       if not cur.fetchone():
           raise HTTPException(status_code=404, detail="Session not found")
       
       # Delete in correct order
       cur.execute("DELETE FROM matches WHERE session_id = %s", (session_id,))
       cur.execute("DELETE FROM user_feedback WHERE session_id = %s", (session_id,))
       cur.execute("DELETE FROM query_images WHERE session_id = %s", (session_id,))
       cur.execute("DELETE FROM gallery_images WHERE session_id = %s", (session_id,))
       cur.execute(
           """DELETE FROM animal_crops 
              WHERE uploaded_image_id IN (SELECT id FROM uploaded_images WHERE session_id = %s)""",
           (session_id,)
       )
       cur.execute("DELETE FROM uploaded_images WHERE session_id = %s", (session_id,))
       cur.execute("DELETE FROM reid_sessions WHERE id = %s", (session_id,))
       conn.commit()
   
   # Delete files
   folder_path = os.path.join(UPLOAD_DIR, "reid", session_id)
   if os.path.exists(folder_path):
       shutil.rmtree(folder_path)
   
   return {"message": "Session deleted successfully"}


class FeedbackRequest(BaseModel):
    session_id: str
    query_image_id: int
    gallery_image_id: int
    is_correct: bool

@router.post("/feedback")
async def submit_feedback(
    request: FeedbackRequest,
    user_id: int = Depends(get_current_user)
):
    """Submit match feedback"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify session ownership
            cur.execute("SELECT id FROM reid_sessions WHERE id = %s AND user_id = %s", 
                       (request.session_id, user_id))
            if not cur.fetchone():
                raise HTTPException(status_code=403, detail="Access denied")
            
            # Check existing feedback
            cur.execute(
                """SELECT id FROM user_feedback 
                   WHERE session_id = %s AND query_image_id = %s AND gallery_image_id = %s""",
                (request.session_id, request.query_image_id, request.gallery_image_id)
            )
            existing = cur.fetchone()
            
            if existing:
                cur.execute(
                    "UPDATE user_feedback SET is_correct = %s, timestamp = NOW() WHERE id = %s",
                    (request.is_correct, existing[0])
                )
                feedback_id = existing[0]
            else:
                cur.execute(
                    """INSERT INTO user_feedback (session_id, query_image_id, gallery_image_id, is_correct)
                       VALUES (%s, %s, %s, %s) RETURNING id""",
                    (request.session_id, request.query_image_id, request.gallery_image_id, request.is_correct)
                )
                feedback_id = cur.fetchone()[0]
            
            conn.commit()
            return {"message": "Feedback recorded", "id": feedback_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Feedback error: {str(e)}")
        if conn:
            conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()


@router.get("/feedback")
async def get_feedback(session_id: str, user_id: int = Depends(get_current_user)):
   """Get feedback for a session"""
   conn = get_db_connection()
   with conn.cursor() as cur:
       cur.execute(
           """SELECT f.query_image_id, f.gallery_image_id, f.is_correct
              FROM user_feedback f
              JOIN reid_sessions s ON f.session_id = s.id
              WHERE f.session_id = %s AND s.user_id = %s""",
           (session_id, user_id)
       )
       
       feedback = []
       for row in cur.fetchall():
           feedback.append({
               "query_image_id": row[0],
               "gallery_image_id": row[1],
               "is_correct": row[2]
           })
       
       return feedback


def _session_feedback_rows(cur, session_id):
    """Every cluster_feedback row of the session, oldest first, as the API returns them."""
    cur.execute("""
        SELECT iteration, image_id, medoid_id, is_correct, source
        FROM cluster_feedback
        WHERE session_id = %s
        ORDER BY iteration, id
    """, (session_id,))
    return [
        {"iteration": row[0], "image_id": row[1], "medoid_id": row[2], "is_correct": row[3], "source": row[4]}
        for row in cur.fetchall()
    ]


@router.get("/cluster-feedback")
async def get_cluster_feedback(session_id: str, user_id: int = Depends(get_current_user)):
    """Get cluster feedback for a session"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify session belongs to user
            cur.execute(
                "SELECT id FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            if not cur.fetchone():
                raise HTTPException(status_code=404, detail="Session not found")

            return {"feedback": _session_feedback_rows(cur, session_id)}
    finally:
        if conn:
            conn.close()


@router.get("/download/{session_id}")
async def download_results(session_id: str, user_id: int = Depends(get_current_user)):
    """Download results as ZIP with images"""
    import io
    import cv2
    from datetime import datetime
    
    conn = get_db_connection()
    
    try:
        with conn.cursor() as cur:
            # Verify ownership and completion
            cur.execute(
                "SELECT processing_status FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            session_data = cur.fetchone()
            if not session_data:
                raise HTTPException(status_code=404, detail="Session not found")
            
            if session_data[0] != 'completed':
                raise HTTPException(status_code=400, detail="Processing not completed")
            
            # Get results with all paths
            cur.execute(
                """
                SELECT q.id, qac.cropped_image_path, qui.image_path,
                       m.rank, m.score, gac.cropped_image_path, g.animal_id,
                       f.is_correct, m.gallery_image_id, g.session_id, qac.crop_coordinates
                FROM query_images q
                JOIN animal_crops qac ON q.animal_crop_id = qac.id
                JOIN uploaded_images qui ON qac.uploaded_image_id = qui.id
                JOIN matches m ON q.id = m.query_image_id
                JOIN gallery_images g ON m.gallery_image_id = g.id
                JOIN animal_crops gac ON g.animal_crop_id = gac.id
                LEFT JOIN user_feedback f ON (f.query_image_id = q.id AND f.gallery_image_id = g.id)
                WHERE q.session_id = %s
                ORDER BY q.id, m.rank
                """,
                (session_id,)
            )
            
            results = cur.fetchall()
        
        # Create ZIP
        zip_buffer = io.BytesIO()
        session_dir = os.path.join(UPLOAD_DIR, "reid", session_id)
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
            # Group by query
            query_groups = {}
            for row in results:
                q_id = row[0]
                if q_id not in query_groups:
                    query_groups[q_id] = []
                query_groups[q_id].append(row)
            
            # Create collages
            for q_id, matches in query_groups.items():
                if not matches:
                    continue
                    
                # Read query image
                query_crop_path = os.path.join(session_dir, matches[0][1])
                if not os.path.exists(query_crop_path):
                    continue
                    
                query_img = cv2.imread(query_crop_path)
                if query_img is None:
                    continue
                
                # Create collage
                h, w = query_img.shape[:2]
                collage_width = w * 6
                collage_height = h * 2
                collage = np.ones((collage_height, collage_width, 3), dtype=np.uint8) * 255
                
                # Place query image
                collage[0:h, 0:w] = query_img
                cv2.putText(collage, "Query", (10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                
                # Place top 10 matches
                for i, match in enumerate(matches[:10]):
                    if i >= 10:
                        break
                        
                    gallery_session_id = match[9]  # g.session_id from query
                    if gallery_session_id and gallery_session_id != session_id:
                        # Gallery image from different session (global gallery)
                        gallery_crop_path = os.path.join(UPLOAD_DIR, "reid", gallery_session_id, match[5])
                    else:
                        # Gallery image from current session
                        gallery_crop_path = os.path.join(session_dir, match[5])
                    
                    if os.path.exists(gallery_crop_path):
                        gallery_img = cv2.imread(gallery_crop_path)
                        if gallery_img is not None:
                            gallery_img = cv2.resize(gallery_img, (w, h))
                            
                            # Position in grid
                            row = 0 if i < 5 else 1
                            col = (i % 5) + 1
                            x_offset = col * w
                            y_offset = row * h
                            
                            # # Add feedback border if exists
                            # if match[7] is not None:  # has feedback
                            #     color = (0, 255, 0) if match[7] else (0, 0, 255)
                            #     cv2.rectangle(gallery_img, (0, 0), (w-1, h-1), color, 3)
                            
                            # collage[y_offset:y_offset+h, x_offset:x_offset+w] = gallery_img
                            
                            # # Add text
                            # text = f"#{match[3]} ID:{match[6]} Score:{match[4]:.3f}"
                            # cv2.putText(collage, text, (x_offset + 5, y_offset + h + 25), 
                            #            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


                            # Add feedback border if exists
                            if match[7] is not None:
                                color = (0, 255, 0) if match[7] else (0, 0, 255)
                                cv2.rectangle(gallery_img, (0, 0), (w-1, h-1), color, 3)

                            # Place the image
                            collage[y_offset:y_offset+h, x_offset:x_offset+w] = gallery_img

                            # Draw semi-transparent black background
                            overlay = collage.copy()
                            cv2.rectangle(overlay,
                                        (x_offset, y_offset),
                                        (x_offset + 200, y_offset + 40),
                                        (0, 0, 0),
                                        -1)
                            alpha = 0.6
                            cv2.addWeighted(overlay, alpha, collage, 1 - alpha, 0, dst=collage)

                            # Add text
                            cv2.putText(collage, f"Rank: {match[3]}, ID: {match[6]}", 
                                        (x_offset + 5, y_offset + 15),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.45,
                                        (255, 255, 255),
                                        1,
                                        cv2.LINE_AA)

                            cv2.putText(collage, f"Score: {match[4]:.3f}", 
                                        (x_offset + 5, y_offset + 32),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.45,
                                        (255, 255, 255),
                                        1,
                                        cv2.LINE_AA)

                
                # Save collage
                _, buffer = cv2.imencode('.jpg', collage)
                zf.writestr(f"query_{q_id}_results.jpg", buffer.tobytes())
            
            # Create annotated original images with bounding boxes
            processed_originals = set()  # Track to avoid duplicates
            for q_id, matches in query_groups.items():
                if not matches:
                    continue
                    
                # Get original image path and crop coordinates
                original_path_rel = matches[0][2]  # qui.image_path from query
                crop_coords_json = matches[0][10]  # qac.crop_coordinates
                
                if not crop_coords_json or original_path_rel in processed_originals:
                    continue
                    
                original_path = os.path.join(session_dir, original_path_rel)
                if not os.path.exists(original_path):
                    continue
                    
                try:
                    # Parse crop coordinates (handle both string and dict cases)
                    if isinstance(crop_coords_json, str):
                        crop_coords = json.loads(crop_coords_json)
                    elif isinstance(crop_coords_json, dict):
                        crop_coords = crop_coords_json
                    else:
                        logger.warning(f"Unexpected crop_coords type: {type(crop_coords_json)}")
                        continue
                    
                    # Read original image
                    original_img = cv2.imread(original_path)
                    if original_img is None:
                        continue
                        
                    # Draw bounding box
                    if 'x' in crop_coords and 'y' in crop_coords:
                        x = int(crop_coords['x'])
                        y = int(crop_coords['y'])
                        w = int(crop_coords['width'])
                        h = int(crop_coords['height'])
                        confidence = crop_coords.get('confidence', 0.0)
                        
                        # Draw rectangle (green for detected animals, red for no detection)
                        color = (0, 255, 0) if confidence > 0 else (0, 0, 255)
                        cv2.rectangle(original_img, (x, y), (x + w, y + h), color, 3)
                        
                        # Add confidence text
                        if confidence > 0:
                            text = f"Animal: {confidence:.2f}"
                        else:
                            text = "No detection"
                        cv2.putText(original_img, text, (x, y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    
                    # Save annotated original
                    _, buffer = cv2.imencode('.jpg', original_img)
                    filename = f"annotated_originals/query_{q_id}_original_with_bbox.jpg"
                    zf.writestr(filename, buffer.tobytes())
                    processed_originals.add(original_path_rel)
                    
                except Exception as e:
                    logger.warning(f"Failed to annotate original image {original_path}: {str(e)}")
                    continue
            
            # Add CSV
            csv_content = "query_id,rank,gallery_animal_id,score,feedback\n"
            for row in results:
                q_id, _, _, rank, score, _, animal_id, is_correct, _, _, _ = row
                feedback = "correct" if is_correct is True else "incorrect" if is_correct is False else "no_feedback"
                csv_content += f"{q_id},{rank},{animal_id},{score:.4f},{feedback}\n"
            
            # zf.writestr("results.csv", csv_content)
            
            # Add info file
            info = f"ReID Results - Session {session_id}\n"
            info += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            info += f"Total queries: {len(query_groups)}\n"
            info += f"Total matches: {len(results)}\n"
            info += f"\nContents:\n"
            info += f"- query_X_results.jpg: Collage showing query and top matches\n"
            info += f"- annotated_originals/: Original images with bounding boxes\n"
            info += f"- results.csv: Detailed match scores and feedback\n"
            zf.writestr("session_info.txt", info)
        
        zip_buffer.seek(0)
        
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename=reid_results_{session_id}.zip"}
        )
    except Exception as e:
        logger.error(f"Download error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()


@router.get("/images/{session_id}/{image_path:path}")
async def get_image(session_id: str, image_path: str, user_id: int = Depends(get_current_user)):
   """Get session image"""
   conn = get_db_connection()
   
   # Verify ownership or global gallery access
   with conn.cursor() as cur:
       # Check if user owns the session
       cur.execute("SELECT id FROM reid_sessions WHERE id = %s AND user_id = %s", (session_id, user_id))
       user_owns_session = cur.fetchone() is not None
       
       if not user_owns_session:
           # Check if this is a global gallery image that the user can access
           # Extract crop filename from image_path
           crop_filename = image_path.split('/')[-1] if '/' in image_path else image_path
           
           cur.execute("""
               SELECT 1 FROM gallery_images g
               JOIN animal_crops ac ON g.animal_crop_id = ac.id
               WHERE g.session_id = %s AND g.is_global = true 
               AND ac.cropped_image_path LIKE %s
           """, (session_id, f"%{crop_filename}"))
           
           is_global_image = cur.fetchone() is not None
           
           if not is_global_image:
               raise HTTPException(status_code=403, detail="Access denied")
   
   file_path = os.path.join(UPLOAD_DIR, "reid", session_id, image_path)
   
   if not os.path.exists(file_path):
       raise HTTPException(status_code=404, detail="Image not found")
   
   return FileResponse(file_path)

# Note: Global images are stored in their original session directories, not in a centralized location
# Use the regular /images/{session_id}/{image_path:path} endpoint instead

@router.get("/gallery-preview/{species_id}")
async def get_gallery_preview(
   species_id: int,
   limit: int = Query(8, ge=1, le=20),
   user_id: int = Depends(get_current_user)
):
   """Get gallery preview for species"""
   conn = get_db_connection()
   with conn.cursor() as cur:
       cur.execute(
           """
           SELECT ac.cropped_image_path, g.animal_id, g.is_global, g.session_id
           FROM gallery_images g
           JOIN animal_crops ac ON g.animal_crop_id = ac.id
           WHERE g.species_id = %s AND (g.user_id = %s OR g.is_global = true)
           ORDER BY g.is_global DESC, g.created_at DESC
           LIMIT %s
           """,
           (species_id, user_id, limit)
       )
       
       preview = []
       for row in cur.fetchall():
           preview.append({
               "image_path": row[0],
               "animal_id": row[1],
               "is_global": row[2],
               "session_id": row[3]
           })
       
       return {"preview_images": preview}


      # Add gallery management endpoints
@router.get("/gallery-sets")
async def get_user_gallery_sets(user_id: int = Depends(get_current_user)):
    """Get user's gallery sets by species"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT c.id, c.name,
                       COUNT(DISTINCT g.animal_id) as animal_count,
                       COUNT(g.id) as image_count,
                       MAX(g.created_at) as last_updated
                FROM gallery_images g
                JOIN classes c ON g.species_id = c.id
                WHERE g.user_id = %s AND g.is_global = false
                GROUP BY c.id, c.name
                ORDER BY c.name
                """,
                (user_id,)
            )
            
            sets = []
            for row in cur.fetchall():
                sets.append({
                    "species_id": row[0],
                    "species_name": row[1],
                    "animal_count": row[2],
                    "image_count": row[3],
                    "last_updated": row[4].strftime("%Y-%m-%d %H:%M:%S") if row[4] else None
                })
            
            return {"gallery_sets": sets}
    finally:
        if conn:
            conn.close()

@router.get("/gallery-sets/{species_id}/preview")
async def preview_gallery_set(
    species_id: int,
    limit: int = Query(20, ge=1, le=50),
    user_id: int = Depends(get_current_user)
):
    """Preview images in a gallery set"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Log debug information
            logger.info(f"Gallery preview request: species_id={species_id}, user_id={user_id}, limit={limit}")
            
            # Check total gallery images for this species and user (including global)
            cur.execute(
                "SELECT COUNT(*) FROM gallery_images WHERE species_id = %s AND user_id = %s",
                (species_id, user_id)
            )
            total_count = cur.fetchone()[0]
            logger.info(f"Total gallery images for user {user_id}, species {species_id}: {total_count}")
            
            # Check how many are global vs private
            cur.execute(
                "SELECT is_global, COUNT(*) FROM gallery_images WHERE species_id = %s AND user_id = %s GROUP BY is_global",
                (species_id, user_id)
            )
            counts = cur.fetchall()
            logger.info(f"Gallery images breakdown: {counts}")
            
            cur.execute(
                """
                SELECT ac.cropped_image_path, g.animal_id, g.session_id, g.is_global
                FROM gallery_images g
                JOIN animal_crops ac ON g.animal_crop_id = ac.id
                WHERE g.species_id = %s AND g.user_id = %s
                ORDER BY g.created_at DESC
                LIMIT %s
                """,
                (species_id, user_id, limit)
            )
            
            images = []
            for row in cur.fetchall():
                images.append({
                    "image_path": row[0],
                    "animal_id": row[1],
                    "session_id": row[2],
                    "is_global": row[3]
                })
            
            return {"images": images}
    finally:
        if conn:
            conn.close()

@router.get("/gallery-sets/{species_id}/download")
async def download_gallery_set(
    species_id: int,
    user_id: int = Depends(get_current_user)
):
    """Download all gallery images for a species"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Get species name
            cur.execute("SELECT name FROM classes WHERE id = %s", (species_id,))
            species_name = cur.fetchone()[0]
            
            # Get all gallery images (both private and contributed to global)
            cur.execute(
                """
                SELECT ac.cropped_image_path, g.animal_id, g.session_id
                FROM gallery_images g
                JOIN animal_crops ac ON g.animal_crop_id = ac.id
                WHERE g.species_id = %s AND g.user_id = %s
                ORDER BY g.animal_id, g.created_at
                """,
                (species_id, user_id)
            )
            images = cur.fetchall()
            
        if not images:
            raise HTTPException(status_code=404, detail="No images found")
        
        # Create ZIP
        zip_buffer = io.BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
            for crop_path, animal_id, session_id in images:
                # Find the actual file in the session directory
                full_path = os.path.join(UPLOAD_DIR, "reid", session_id, crop_path)
                
                if os.path.exists(full_path):
                    # Add to zip with organized structure
                    filename = f"{animal_id}/{os.path.basename(crop_path)}"
                    with open(full_path, 'rb') as f:
                        zf.writestr(filename, f.read())
                else:
                    logger.warning(f"Gallery image not found: {full_path}")
            
            # Add metadata
            metadata = f"Gallery Set: {species_name}\n"
            metadata += f"Downloaded: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            metadata += f"Total images: {len(images)}\n"
            metadata += f"Unique animals: {len(set(img[1] for img in images))}\n"
            zf.writestr("metadata.txt", metadata)
        
        zip_buffer.seek(0)
        
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename=gallery_{species_name.replace(' ', '_')}.zip"}
        )
    finally:
        if conn:
            conn.close()


# ========== CLUSTERING ENDPOINTS ==========

@router.get("/clustering-results/{session_id}")
async def get_clustering_results(session_id: str, user_id: int = Depends(get_current_user)):
    """Get clustering results for a session"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify ownership and get session info
            cur.execute(
                "SELECT processing_status, progress_percentage, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            session_data = cur.fetchone()
            if not session_data:
                raise HTTPException(status_code=404, detail="Session not found")

            status, progress, is_clustering = session_data

            if not is_clustering:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            if status != 'completed':
                return {
                    "session_id": session_id,
                    "processing_status": status,
                    "progress_percentage": progress or 0,
                    "clusters": []
                }

            # Get latest iteration
            cur.execute("""
                SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s
            """, (session_id,))
            latest_iteration = cur.fetchone()[0]

            if latest_iteration is None:
                return {
                    "session_id": session_id,
                    "processing_status": status,
                    "progress_percentage": progress,
                    "iteration": 0,
                    "clusters": []
                }

            # Get cluster assignments for latest iteration
            cur.execute("""
                SELECT ca.cluster_label, ca.image_id, ca.is_medoid,
                       ac.cropped_image_path
                FROM cluster_assignments ca
                JOIN uploaded_images ui ON ca.image_id = ui.id
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ca.session_id = %s AND ca.iteration = %s AND ca.cluster_label >= 0
                ORDER BY ca.cluster_label, ca.is_medoid DESC, ca.image_id
            """, (session_id, latest_iteration))

            rows = cur.fetchall()

            # Group by cluster
            clusters = {}
            for cluster_label, image_id, is_medoid, image_path in rows:
                if cluster_label not in clusters:
                    clusters[cluster_label] = {
                        "cluster_id": cluster_label,
                        "medoid_image_id": None,
                        "medoid_image_path": None,
                        "images": []
                    }

                if is_medoid:
                    clusters[cluster_label]["medoid_image_id"] = image_id
                    clusters[cluster_label]["medoid_image_path"] = image_path

                clusters[cluster_label]["images"].append({
                    "image_id": image_id,
                    "image_path": image_path
                })

            clusters = {k:v for k, v in clusters.items() if len(v['images'])> 1}

            # Cluster numbers are stable across iterations (stabilise_labels), so number order is
            # the display order.
            clusters_list = sorted(clusters.values(), key=lambda c: c['cluster_id'])

            return {
                "session_id": session_id,
                "processing_status": status,
                "progress_percentage": progress,
                "iteration": latest_iteration,
                "clustering_mode": True,
                "clusters": clusters_list
            }

    finally:
        if conn:
            conn.close()


class ClusterFeedbackItem(BaseModel):
    image_id: int
    medoid_id: int
    is_correct: bool


class ClusterFeedbackRequest(BaseModel):
    session_id: str
    feedback: List[ClusterFeedbackItem] = []   # empty for /refine-clustering, which reads stored rows


def save_cluster_feedback(cur, session_id, iteration, items, source='user'):
    """Store answers given while `iteration` is on screen. Only two things are ever deleted:

    1. The earlier answer for the same two images, whichever way round and whichever iteration it was
       given in - one answer per pair.
    2. For a suggested outlier (it has an is_outlier_suggestion row in this iteration), its other "yes"
       rows from this iteration: it may be suggested to several clusters but can join only one, so the
       latest "yes" wins. "No" rows are never touched, nor are rows from earlier iterations.

    Cluster members therefore never lose feedback: ML = always together, CL = never together.

    `source` is stored on every row written: 'user' for answers given on the page, 'merge' for the
    representative must-links POST /merge-clusters writes (lock rows use 'finalize', written elsewhere).
    """
    for item in items:
        x, y = item.image_id, item.medoid_id
        cur.execute("""
            DELETE FROM cluster_feedback
            WHERE session_id = %s
              AND ((image_id = %s AND medoid_id = %s) OR (image_id = %s AND medoid_id = %s))
        """, (session_id, x, y, y, x))
        cur.execute("""
            INSERT INTO cluster_feedback (session_id, iteration, image_id, medoid_id, is_correct, source)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (session_id, iteration, x, y, item.is_correct, source))

        if not item.is_correct:
            continue
        cur.execute("""
            SELECT 1 FROM cluster_assignments
            WHERE session_id = %s AND iteration = %s AND image_id = %s AND is_outlier_suggestion = TRUE
            LIMIT 1
        """, (session_id, iteration, x))
        if cur.fetchone():
            cur.execute("""
                DELETE FROM cluster_feedback
                WHERE session_id = %s AND iteration = %s AND image_id = %s
                  AND is_correct = TRUE AND medoid_id <> %s
            """, (session_id, iteration, x, y))


def confirmed_suggestions(cur, session_id, iteration):
    """{image_id: cluster_label} for suggested outliers the user confirmed ('yes') against that cluster's medoid."""
    cur.execute("""
        SELECT s.image_id, s.suggested_for_cluster
        FROM cluster_assignments s
        JOIN cluster_assignments m ON m.session_id = s.session_id AND m.iteration = s.iteration
             AND m.is_medoid = TRUE AND m.cluster_label = s.suggested_for_cluster
        JOIN cluster_feedback f ON f.session_id = s.session_id AND f.image_id = s.image_id
             AND f.medoid_id = m.image_id AND f.is_correct = TRUE
        WHERE s.session_id = %s AND s.iteration = %s AND s.is_outlier_suggestion = TRUE
    """, (session_id, iteration))
    return {row[0]: row[1] for row in cur.fetchall()}


def _no_detection_images(cur, session_id):
    """[(image_id, original image_path)] for uploads MegaDetector found no animal in: the placeholder
    crop row has detection_confidence = 0 (or there is no crop row at all). Everything downstream
    filters detection_confidence > 0, so these images reach neither the grid nor the clustering;
    the downloads list them explicitly so no upload disappears without a trace."""
    cur.execute("""
        SELECT DISTINCT ui.id, ui.image_path
        FROM uploaded_images ui
        LEFT JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
        WHERE ui.session_id = %s AND NOT COALESCE(ac.detection_confidence > 0, FALSE)
        ORDER BY ui.id
    """, (session_id,))
    return cur.fetchall()


def _ml_components(cur, session_id):
    """{image_id: component index} over the session's must-link rows (is_correct = TRUE, the merge
    endpoint's rows included). An image without any must-link row is absent."""
    cur.execute("""
        SELECT image_id, medoid_id FROM cluster_feedback
        WHERE session_id = %s AND is_correct = TRUE
    """, (session_id,))
    graph = nx.Graph()
    graph.add_edges_from(cur.fetchall())
    return {image_id: idx for idx, comp in enumerate(nx.connected_components(graph)) for image_id in comp}


def _finalized_labels(cur, session_id):
    """{cluster_label: gender} for the session's finalised cluster numbers (finalized_clusters). A row
    whose number a later iteration retired stays in the table; readers intersect with the iteration
    they work on, so it is inert."""
    cur.execute("SELECT cluster_label, gender FROM finalized_clusters WHERE session_id = %s", (session_id,))
    return dict(cur.fetchall())


def _representatives(cur, session_id, iteration):
    """Visual representative of every cluster of `iteration`: the user's choice
    (cluster_representatives) while it is a regular member of that cluster number and in the
    computed medoid's must-link component, otherwise the medoid. Display only.

    Returns ({cluster_label: {"medoid": id, "shown": id, "custom": bool}}, ml component map)."""
    cur.execute("""
        SELECT cluster_label, image_id, is_medoid FROM cluster_assignments
        WHERE session_id = %s AND iteration = %s AND cluster_label >= 0
          AND NOT COALESCE(is_outlier_suggestion, FALSE)
    """, (session_id, iteration))
    medoids, members = {}, {}
    for label, image_id, is_medoid in cur.fetchall():
        members.setdefault(label, set()).add(image_id)
        if is_medoid:
            medoids[label] = image_id

    cur.execute("SELECT cluster_label, image_id FROM cluster_representatives WHERE session_id = %s",
                (session_id,))
    chosen = dict(cur.fetchall())
    component = _ml_components(cur, session_id)

    reps = {}
    for label, medoid_id in medoids.items():
        image_id = chosen.get(label)
        valid = (image_id is not None and image_id != medoid_id
                 and image_id in members.get(label, ())
                 and component.get(medoid_id) is not None
                 and component.get(image_id) == component.get(medoid_id))
        reps[label] = {"medoid": medoid_id, "shown": image_id if valid else medoid_id, "custom": valid}
    return reps, component


def _cluster_dir_names(cur, session_id, iteration):
    """{cluster_label: "Tiger_<n>[_<G>][_<L|R>]"} for the clusters of `iteration`: G the finalised cluster's
    gender letter (GENDER_LETTER; none when unset or not finalised), L|R the computed medoid's flank
    (FLANK_LETTER; none when the flank is NULL).
    Shared by the two image downloads, so folder names and representative file prefixes agree."""
    genders = _finalized_labels(cur, session_id)
    cur.execute("""
        SELECT ca.cluster_label, ac.flank
        FROM cluster_assignments ca
        JOIN animal_crops ac ON ac.uploaded_image_id = ca.image_id
        WHERE ca.session_id = %s AND ca.iteration = %s AND ca.is_medoid = TRUE AND ca.cluster_label >= 0
          AND ac.detection_confidence > 0
    """, (session_id, iteration))
    names = {}
    for label, flank in cur.fetchall():
        parts = [f"Tiger_{label}", GENDER_LETTER.get(genders.get(label)), FLANK_LETTER.get(flank)]
        names[label] = "_".join(p for p in parts if p)
    return names


@router.post("/cluster-feedback")
async def save_feedback(
    request: ClusterFeedbackRequest,
    user_id: int = Depends(get_current_user)
):
    """Store feedback immediately, without reclustering. Returns the rows the session holds afterwards,
    so the page can mirror what the server kept."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (request.session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[0]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (request.session_id,))
            iteration = cur.fetchone()[0] or 0
            # A finalised cluster takes no more answers: its members are locked (POST /finalize-cluster).
            finalized = _finalized_labels(cur, request.session_id)
            if finalized and request.feedback:
                cur.execute("""
                    SELECT cluster_label FROM cluster_assignments
                    WHERE session_id = %s AND iteration = %s AND is_medoid = TRUE
                      AND cluster_label = ANY(%s) AND image_id = ANY(%s)
                    LIMIT 1
                """, (request.session_id, iteration, list(finalized), [f.medoid_id for f in request.feedback]))
                hit = cur.fetchone()
                if hit:
                    raise HTTPException(status_code=400, detail=f"Cluster {hit[0]} is finalised and takes no more answers")
            save_cluster_feedback(cur, request.session_id, iteration, request.feedback)
            rows = _session_feedback_rows(cur, request.session_id)
        conn.commit()
        return {"saved": len(request.feedback), "feedback": rows}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Saving cluster feedback failed: {e}", exc_info=True)
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


class ClusterRepresentativeRequest(BaseModel):
    session_id: str
    cluster_label: int
    image_id: Optional[int] = None   # None resets to the computed medoid


@router.post("/cluster-representative")
async def set_cluster_representative(
    request: ClusterRepresentativeRequest,
    user_id: int = Depends(get_current_user)
):
    """Choose a member as the cluster's visual representative (display only), or reset with
    image_id = null. The image must be a regular member of that cluster number in the latest
    iteration and must-link-connected to the computed medoid (see _representatives)."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (request.session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[0]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (request.session_id,))
            iteration = cur.fetchone()[0]
            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")

            reps, component = _representatives(cur, request.session_id, iteration)
            rep = reps.get(request.cluster_label)
            if rep is None:
                raise HTTPException(status_code=404, detail=f"Cluster {request.cluster_label} not found")
            medoid_id = rep["medoid"]

            if request.image_id is None or request.image_id == medoid_id:
                cur.execute(
                    "DELETE FROM cluster_representatives WHERE session_id = %s AND cluster_label = %s",
                    (request.session_id, request.cluster_label)
                )
                conn.commit()
                return {"cluster_label": request.cluster_label, "representative_image_id": medoid_id,
                        "representative_is_custom": False}

            cur.execute("""
                SELECT 1 FROM cluster_assignments
                WHERE session_id = %s AND iteration = %s AND cluster_label = %s AND image_id = %s
                  AND NOT COALESCE(is_outlier_suggestion, FALSE)
            """, (request.session_id, iteration, request.cluster_label, request.image_id))
            if not cur.fetchone():
                raise HTTPException(status_code=400, detail="Image is not a member of this cluster")
            if component.get(medoid_id) is None or component.get(request.image_id) != component.get(medoid_id):
                raise HTTPException(
                    status_code=400,
                    detail="Image is not must-link-connected to the cluster's representative; answer yes on it first"
                )

            cur.execute("""
                INSERT INTO cluster_representatives (session_id, cluster_label, image_id)
                VALUES (%s, %s, %s)
                ON CONFLICT (session_id, cluster_label)
                DO UPDATE SET image_id = EXCLUDED.image_id, created_at = NOW()
            """, (request.session_id, request.cluster_label, request.image_id))
            conn.commit()
            return {"cluster_label": request.cluster_label, "representative_image_id": request.image_id,
                    "representative_is_custom": True}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Setting cluster representative failed: {e}", exc_info=True)
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


class FinalizeClusterRequest(BaseModel):
    session_id: str
    cluster_label: int
    finalized: bool          # true = finalise, false = undo


@router.post("/finalize-cluster")
async def finalize_cluster(
    request: FinalizeClusterRequest,
    user_id: int = Depends(get_current_user)
):
    """Finalise a cluster of the latest iteration or undo that.

    Finalise: one cluster_feedback must-link row (source = 'finalize') per regular member that has no
    row for the pair yet, against the current medoid, stamped with the current iteration; plus the
    finalized_clusters row. Refused while a member holds a 'no' against the medoid: a recluster has to
    apply it first. Undo: the 'finalize' rows of the cluster's current members and the
    finalized_clusters row are deleted; user and merge rows stay.
    Returns the session's finalised clusters and its feedback rows, for the page to mirror."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (request.session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[0]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (request.session_id,))
            iteration = cur.fetchone()[0]
            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")

            if request.finalized:
                cur.execute("""
                    SELECT image_id FROM cluster_assignments
                    WHERE session_id = %s AND iteration = %s AND cluster_label = %s AND is_medoid = TRUE
                """, (request.session_id, iteration, request.cluster_label))
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=404, detail=f"Cluster {request.cluster_label} not found")
                medoid_id = row[0]
                # A 'no' between the medoid and a current member, not yet applied by a recluster
                cur.execute("""
                    SELECT COUNT(*) FROM cluster_feedback f
                    JOIN cluster_assignments ca
                      ON ca.session_id = f.session_id AND ca.iteration = %s AND ca.cluster_label = %s
                     AND NOT COALESCE(ca.is_outlier_suggestion, FALSE)
                     AND ca.image_id = CASE WHEN f.medoid_id = %s THEN f.image_id ELSE f.medoid_id END
                    WHERE f.session_id = %s AND f.is_correct = FALSE AND %s IN (f.image_id, f.medoid_id)
                """, (iteration, request.cluster_label, medoid_id, request.session_id, medoid_id))
                if cur.fetchone()[0]:
                    raise HTTPException(
                        status_code=400,
                        detail="A member of this cluster still has a 'no' against the representative; recluster first, then finalise"
                    )
                cur.execute("""
                    INSERT INTO finalized_clusters (session_id, cluster_label) VALUES (%s, %s)
                    ON CONFLICT (session_id, cluster_label) DO NOTHING
                """, (request.session_id, request.cluster_label))
                # Lock: a must-link row per member that has no row for the pair yet (either direction)
                cur.execute("""
                    INSERT INTO cluster_feedback (session_id, iteration, image_id, medoid_id, is_correct, source)
                    SELECT ca.session_id, %s, ca.image_id, %s, TRUE, 'finalize'
                    FROM cluster_assignments ca
                    WHERE ca.session_id = %s AND ca.iteration = %s AND ca.cluster_label = %s
                      AND NOT COALESCE(ca.is_outlier_suggestion, FALSE) AND ca.image_id <> %s
                      AND NOT EXISTS (
                          SELECT 1 FROM cluster_feedback f
                          WHERE f.session_id = ca.session_id
                            AND ((f.image_id = ca.image_id AND f.medoid_id = %s)
                                 OR (f.image_id = %s AND f.medoid_id = ca.image_id))
                      )
                """, (iteration, medoid_id, request.session_id, iteration, request.cluster_label,
                      medoid_id, medoid_id, medoid_id))
                logger.info(f"Finalised cluster {request.cluster_label} of session {request.session_id}: "
                            f"{cur.rowcount} lock rows written")
            else:
                cur.execute("""
                    DELETE FROM cluster_feedback
                    WHERE session_id = %s AND source = 'finalize'
                      AND image_id IN (
                          SELECT image_id FROM cluster_assignments
                          WHERE session_id = %s AND iteration = %s AND cluster_label = %s
                            AND NOT COALESCE(is_outlier_suggestion, FALSE))
                """, (request.session_id, request.session_id, iteration, request.cluster_label))
                logger.info(f"Un-finalised cluster {request.cluster_label} of session {request.session_id}: "
                            f"{cur.rowcount} lock rows deleted")
                cur.execute(
                    "DELETE FROM finalized_clusters WHERE session_id = %s AND cluster_label = %s",
                    (request.session_id, request.cluster_label)
                )
            conn.commit()
            finalized = _finalized_labels(cur, request.session_id)
            rows = _session_feedback_rows(cur, request.session_id)
        return {
            "finalized": [{"cluster_label": label, "gender": gender} for label, gender in sorted(finalized.items())],
            "feedback": rows
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Finalising cluster failed: {e}", exc_info=True)
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


class ClusterGenderRequest(BaseModel):
    session_id: str
    cluster_label: int
    gender: Optional[str] = None   # one of CLUSTER_GENDERS, or null to clear


@router.post("/cluster-gender")
async def set_cluster_gender(
    request: ClusterGenderRequest,
    user_id: int = Depends(get_current_user)
):
    """Set or clear the gender label of a finalised cluster. Returns the session's finalised clusters."""
    if request.gender is not None and request.gender not in CLUSTER_GENDERS:
        raise HTTPException(status_code=400, detail=f"gender must be one of {CLUSTER_GENDERS} or null")
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (request.session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[0]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            cur.execute("""
                UPDATE finalized_clusters SET gender = %s
                WHERE session_id = %s AND cluster_label = %s
            """, (request.gender, request.session_id, request.cluster_label))
            if cur.rowcount == 0:
                raise HTTPException(status_code=400, detail=f"Cluster {request.cluster_label} is not finalised")
            conn.commit()
            finalized = _finalized_labels(cur, request.session_id)
        return {"finalized": [{"cluster_label": label, "gender": gender} for label, gender in sorted(finalized.items())]}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Setting cluster gender failed: {e}", exc_info=True)
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


@router.post("/refine-clustering")
async def refine_clustering(
    request: ClusterFeedbackRequest,
    background_tasks: BackgroundTasks,
    user_id: int = Depends(get_current_user)
):
    """Refine clustering based on user feedback"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify ownership and clustering mode
            cur.execute(
                "SELECT id, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (request.session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[1]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            # Get latest iteration
            cur.execute("""
                SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s
            """, (request.session_id,))
            current_iteration = cur.fetchone()[0] or 0
            next_iteration = current_iteration + 1

            # Feedback is already stored, one row per click (POST /cluster-feedback); nothing is
            # rewritten here, so each row keeps the iteration it was given in.

            # Update session status to 'processing' immediately (before background task starts)
            # This prevents race condition where frontend polls before background task updates status
            cur.execute(
                "UPDATE reid_sessions SET processing_status = 'processing' WHERE id = %s",
                (request.session_id,)
            )
            conn.commit()

            # Get all feedback for this session (cumulative)
            cur.execute("""
                SELECT image_id, medoid_id, is_correct, source
                FROM cluster_feedback
                WHERE session_id = %s
                ORDER BY iteration, id
            """, (request.session_id,))
            all_feedback = cur.fetchall()

            # Convert feedback to ML/CL pairs
            # ML pairs: same medoid + is_correct=True
            # CL pairs: different medoid + is_correct=False 
            ml_pairs = []
            cl_pairs = []

            # Get image indices mapping
            cur.execute("""
                SELECT ui.id, ROW_NUMBER() OVER (ORDER BY ui.id) - 1 as idx
                FROM uploaded_images ui
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ui.session_id = %s AND ac.detection_confidence > 0
                ORDER BY ui.id
            """, (request.session_id,))
            id_to_idx = {row[0]: row[1] for row in cur.fetchall()}

            logger.info(f"ID to Index mapping: {len(id_to_idx)} images")

            n_lock = 0   # must-links written by finalising or merging (source 'finalize' / 'merge'), one count below
            for img_id, medoid_id, is_correct, source in all_feedback:
                if img_id not in id_to_idx or medoid_id not in id_to_idx:
                    logger.warning(f"Skipping feedback: img_id={img_id} or medoid_id={medoid_id} not in mapping")
                    continue

                img_idx = id_to_idx[img_id]
                medoid_idx = id_to_idx[medoid_id]

                if is_correct and source in ('finalize', 'merge'):
                    ml_pairs.append((img_idx, medoid_idx))
                    n_lock += 1
                elif is_correct:
                    # Must-link: image should be in same cluster as medoid
                    ml_pairs.append((img_idx, medoid_idx))
                    logger.info(f"Added ML pair: image_id={img_id}(idx={img_idx}) <-> medoid_id={medoid_id}(idx={medoid_idx})")
                else:
                    # Cannot-link: image should NOT be in same cluster as medoid
                    cl_pairs.append((img_idx, medoid_idx))
                    logger.info(f"Added CL pair: image_id={img_id}(idx={img_idx}) </> medoid_id={medoid_id}(idx={medoid_idx})")
            logger.info(f"Added {n_lock} ML pairs from finalised clusters and merges")

        # Run refinement in background
        logger.info(f"Starting clustering refinement for session {request.session_id}")
        logger.info(f"Total constraints: {len(ml_pairs)} ML pairs, {len(cl_pairs)} CL pairs")
        background_tasks.add_task(
            _run_clustering_refinement,
            request.session_id,
            next_iteration,
            ml_pairs,
            cl_pairs
        )

        return {
            "message": "Clustering refinement started",
            "session_id": request.session_id,
            "next_iteration": next_iteration
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Clustering refinement error: {str(e)}", exc_info=True)
        if conn:
            conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()


def _run_clustering_refinement(session_id: str, iteration: int, ml_pairs: List, cl_pairs: List):
    """Background task to run clustering refinement"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Update status
            cur.execute("UPDATE reid_sessions SET processing_status = 'processing' WHERE id = %s", (session_id,))
            conn.commit()

        from ReID.clustering.cluster_manager import ClusteringManager
        cluster_mgr = ClusteringManager(session_id, conn)

        # Load features and distance matrix
        cluster_mgr.features = cluster_mgr._load_features()
        cluster_mgr.jaccard_distance_matrix = cluster_mgr._load_distance_matrix()

        if cluster_mgr.features is None or cluster_mgr.jaccard_distance_matrix is None:
            raise ValueError("Features or distance matrix not found")

        # Refine clustering, then give the result the previous round's cluster numbers
        # (constrained_clustering renumbers 0..m-1; stabilise_labels must run after it, before medoids)
        previous_labels = cluster_mgr._load_previous_labels()
        refined_labels = cluster_mgr.refine_clustering(ml_pairs, cl_pairs)
        refined_labels = cluster_mgr.stabilise_labels(previous_labels, refined_labels)

        # Compute medoids
        medoids = cluster_mgr.compute_medoids(refined_labels)

        # Get image IDs
        with conn.cursor() as cur:
            cur.execute("""
                SELECT ui.id
                FROM uploaded_images ui
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ui.session_id = %s AND ac.detection_confidence > 0
                ORDER BY ui.id
            """, (session_id,))
            image_ids = [row[0] for row in cur.fetchall()]

        # Store results
        cluster_mgr.store_clustering_results(iteration, refined_labels, image_ids, medoids)

        # Update status
        with conn.cursor() as cur:
            cur.execute("UPDATE reid_sessions SET processing_status = 'completed' WHERE id = %s", (session_id,))
            conn.commit()

        logger.info(f"Clustering refinement complete for session {session_id}, iteration {iteration}")

    except Exception as e:
        logger.error(f"Clustering refinement failed: {str(e)}", exc_info=True)
        try:
            with conn.cursor() as cur:
                cur.execute("UPDATE reid_sessions SET processing_status = 'failed' WHERE id = %s", (session_id,))
                conn.commit()
        except:
            pass
    finally:
        if conn:
            conn.close()


class MergeClustersRequest(BaseModel):
    session_id: str
    cluster_ids: List[int]     # finalised cluster numbers of the latest iteration, source first, at least two


@router.post("/merge-clusters")
async def merge_clusters(
    request: MergeClustersRequest,
    user_id: int = Depends(get_current_user)
):
    """Merge finalised clusters: one must-link row (source 'merge') between the computed medoids of
    every pair of the selection, applied by the next recluster. Refused when a cannot-link row would
    sit inside one must-link component once those rows exist; the check walks the session's whole
    must-link graph, so a merge confirmed earlier this round counts. Genders that differ across the
    selection are cleared, so the merged cluster asks for one. The iteration is the server's latest."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (request.session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[1]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            labels = list(dict.fromkeys(request.cluster_ids))   # order kept, duplicates dropped
            if len(labels) < 2:
                raise HTTPException(status_code=400, detail="Select at least two clusters to merge")

            cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (request.session_id,))
            iteration = cur.fetchone()[0]
            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")

            finalized = _finalized_labels(cur, request.session_id)
            not_final = [label for label in labels if label not in finalized]
            if not_final:
                raise HTTPException(status_code=400,
                                    detail=f"Only finalised clusters can be merged; not finalised: {not_final}")

            # Medoid and flank of every selected cluster in the latest iteration
            cur.execute("""
                SELECT ca.cluster_label, ca.image_id, ac.flank
                FROM cluster_assignments ca
                JOIN animal_crops ac ON ac.uploaded_image_id = ca.image_id
                WHERE ca.session_id = %s AND ca.iteration = %s AND ca.is_medoid = TRUE
                  AND ca.cluster_label = ANY(%s) AND ac.detection_confidence > 0
            """, (request.session_id, iteration, labels))
            medoid_of, flank_of = {}, {}
            for label, image_id, flank in cur.fetchall():
                medoid_of[label] = image_id
                flank_of[label] = flank
            missing = [label for label in labels if label not in medoid_of]
            if missing:
                raise HTTPException(status_code=400,
                                    detail=f"Clusters {missing} are not in the latest iteration; reload the page")
            if len({flank_of[label] for label in labels if flank_of[label]}) > 1:
                raise HTTPException(status_code=400, detail="Cannot merge clusters of different flanks")

            # Proposed must-links: every pair of medoids
            medoids = [medoid_of[label] for label in labels]
            proposed = [(a, b) for i, a in enumerate(medoids) for b in medoids[i + 1:]]

            # Cannot-link check over must-link components: the session's ML rows (every source) plus the
            # proposed edges. A CL row with both ends in one component makes the constraints inconsistent
            # (the next recluster would hit the assert in constrained_clustering and change nothing).
            cur.execute("SELECT image_id, medoid_id, is_correct FROM cluster_feedback WHERE session_id = %s",
                        (request.session_id,))
            feedback_rows = cur.fetchall()
            base = nx.Graph()
            base.add_edges_from((a, b) for a, b, ok in feedback_rows if ok)
            base_component = {n: i for i, comp in enumerate(nx.connected_components(base)) for n in comp}
            graph = base.copy()
            graph.add_edges_from(proposed)
            component = {n: i for i, comp in enumerate(nx.connected_components(graph)) for n in comp}

            # Cluster of every image in the latest iteration (for the message), and which selected
            # clusters sit in each component (to name the merge pair at fault)
            cur.execute("""
                SELECT image_id, cluster_label FROM cluster_assignments
                WHERE session_id = %s AND iteration = %s AND NOT COALESCE(is_outlier_suggestion, FALSE)
            """, (request.session_id, iteration))
            label_of = dict(cur.fetchall())
            selected_in = {}
            for label in labels:
                selected_in.setdefault(component.get(medoid_of[label]), []).append(label)

            def where(image_id):
                label = label_of.get(image_id, -1)
                return f"cluster {label}" if label >= 0 else "an outlier"

            conflicts = []
            for a, b, ok in feedback_rows:
                if ok or component.get(a) is None or component.get(a) != component.get(b):
                    continue
                la, lb = label_of.get(a, -1), label_of.get(b, -1)
                pre_existing = base_component.get(a) is not None and base_component.get(a) == base_component.get(b)
                via = sorted(set(label for label in selected_in.get(component[a], []) if label not in (la, lb)))
                text = f"{where(a)} and {where(b)} (images {a} and {b} marked different"
                if pre_existing:
                    text += "; already in conflict before this merge"
                elif via:
                    text += f"; both would join through cluster(s) {via}"
                text += ")"
                conflicts.append({"image_id": a, "other_image_id": b, "cluster": la, "other_cluster": lb,
                                  "pre_existing": pre_existing, "message": text})
            if conflicts:
                logger.warning(f"Merge of clusters {labels} refused: {len(conflicts)} cannot-link conflict(s)")
                return {
                    "success": False,
                    "message": "Cannot merge: " + "; ".join(c["message"] for c in conflicts),
                    "conflicts": conflicts
                }

            # Genders: when the set ones disagree, clear them all so the merged cluster asks for one
            genders = sorted({finalized[label] for label in labels if finalized.get(label)})
            gender_cleared = None
            if len(genders) > 1:
                cur.execute(
                    "UPDATE finalized_clusters SET gender = NULL WHERE session_id = %s AND cluster_label = ANY(%s)",
                    (request.session_id, labels)
                )
                gender_cleared = genders

            items = [ClusterFeedbackItem(image_id=a, medoid_id=b, is_correct=True) for a, b in proposed]
            save_cluster_feedback(cur, request.session_id, iteration, items, source='merge')
            conn.commit()
            rows = _session_feedback_rows(cur, request.session_id)

            logger.info(f"Merge of clusters {labels} prepared: {len(proposed)} must-link rows (source 'merge'), "
                        f"iteration {iteration}" + (f", genders cleared {genders}" if gender_cleared else ""))
            message = (f"Clusters {labels} will be merged on the next recluster "
                       f"({len(proposed)} must-links between their representatives written).")
            if gender_cleared:
                message += (f" Their genders differed ({', '.join(genders)}) and were cleared; "
                            f"pick the merged cluster's gender after reclustering.")
            return {
                "success": True,
                "message": message,
                "merged": labels,
                "rows_written": len(proposed),
                "gender_cleared": gender_cleared,
                "feedback": rows
            }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Cluster merge error: {str(e)}", exc_info=True)
        if conn:
            conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()


@router.get("/all-cluster-similarities/{session_id}")
async def get_all_cluster_similarities(
    session_id: str,
    top_k: int = Query(10, description="Number of similar clusters to return per cluster"),
    user_id: int = Depends(get_current_user),
):
    """
    Pre-compute similarities between all cluster medoid pairs.
    Returns a map of cluster_id -> ranked list of other clusters.
    Used for merge mode to display similar clusters; finalised clusters only (both sides).
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify ownership
            cur.execute(
                "SELECT id, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            session = cur.fetchone()
            if not session:
                raise HTTPException(status_code=403, detail="Access denied")
            if not session[1]:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")

            # Get latest iteration
            cur.execute(
                "SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s",
                (session_id,)
            )
            latest_iteration = cur.fetchone()[0]

            if latest_iteration is None:
                return {
                    "session_id": session_id,
                    "iteration": 0,
                    "cluster_similarities": {}
                }

            logger.info(f"Computing cluster similarities for session {session_id}")

            # Load features from stored numpy file (clustering mode stores features as .npy)
            # session_dir = os.path.join(UPLOAD_DIR, "reid", session_id)
            # features_path = os.path.join(session_dir, "features.npy")

            matrix_dir = os.path.join(REID_UPLOAD_DIR, session_id)

            features_path = os.path.join(matrix_dir, "features.npy")

            if not os.path.exists(features_path):
                logger.error(f"Features file not found: {features_path}")
                return {
                    "session_id": session_id,
                    "iteration": latest_iteration,
                    "cluster_similarities": {}
                }

            # Load features
            try:
                features = np.load(features_path)
                logger.info(f"Loaded features from {features_path}, shape: {features.shape}")
            except Exception as e:
                logger.error(f"Error loading features: {e}")
                return {
                    "session_id": session_id,
                    "iteration": latest_iteration,
                    "cluster_similarities": {}
                }

            # Get image ID to index mapping (same as used during clustering)
            cur.execute("""
                SELECT ui.id, ROW_NUMBER() OVER (ORDER BY ui.id) - 1 as idx
                FROM uploaded_images ui
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ui.session_id = %s AND ac.detection_confidence > 0
                ORDER BY ui.id
            """, (session_id,))
            id_to_idx = {row[0]: row[1] for row in cur.fetchall()}

            # Merge is for finalised clusters only: every other cluster is left out of the view
            finalized = _finalized_labels(cur, session_id)
            # Get all medoids with their cluster info
            cur.execute("""
                SELECT ca.cluster_label, ca.image_id, ac.cropped_image_path, ac.flank
                FROM cluster_assignments ca
                JOIN uploaded_images ui ON ca.image_id = ui.id
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ca.session_id = %s AND ca.iteration = %s
                  AND ca.is_medoid = true
                  AND ca.cluster_label >= 0
                ORDER BY ca.cluster_label
            """, (session_id, latest_iteration))

            medoids = []
            for cluster_label, image_id, image_path, flank in cur.fetchall():
                if cluster_label not in finalized:
                    continue
                if image_id not in id_to_idx:
                    logger.warning(f"Image {image_id} not in index mapping, skipping")
                    continue

                idx = id_to_idx[image_id]
                if idx >= features.shape[0]:
                    logger.warning(f"Index {idx} out of bounds for features shape {features.shape}")
                    continue

                medoids.append({
                    "cluster_id": cluster_label,
                    "image_id": image_id,
                    "image_path": image_path,
                    "flank": flank,            # 'left' | 'right' | None
                    "embedding": features[idx]
                })

            logger.info(f"Found {len(medoids)} clusters with valid embeddings")

            if len(medoids) < 2:
                logger.warning(f"Not enough clusters for similarity computation (found {len(medoids)})")
                return {
                    "session_id": session_id,
                    "iteration": latest_iteration,
                    "cluster_similarities": {}
                }

            # Picture shown per cluster: the user's chosen representative while valid, else the medoid.
            # Similarities below stay medoid-to-medoid; only the thumbnail and its id change.
            reps, _ = _representatives(cur, session_id, latest_iteration)
            shown_ids = [r["shown"] for r in reps.values()]
            crop_path_of = {}
            if shown_ids:
                cur.execute("""
                    SELECT ui.id, ac.cropped_image_path
                    FROM uploaded_images ui JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                    WHERE ui.id = ANY(%s)
                """, (shown_ids,))
                crop_path_of = dict(cur.fetchall())
            for m in medoids:
                rep = reps.get(m["cluster_id"])
                shown = rep["shown"] if rep else m["image_id"]
                m["shown_image_id"] = shown
                m["shown_image_path"] = crop_path_of.get(shown, m["image_path"])

            # Initialize descriptor for similarity computation
            from ReID.wrapper.Megadescriptor_wrapper import MegaDescriptorWrapper
            
            from ReID.wrapper.MiewIDWrapper import MiewIDWrapper

            # descriptor = MiewIDWrapper() if feature_model == "miewid" else MegaDescriptorWrapper()

            descriptor = MiewIDWrapper() if features.shape[1]==2152 else MegaDescriptor()

            # Prepare all embeddings as matrix
            all_embeddings = np.array([m["embedding"] for m in medoids])
            logger.info(f"Computing pairwise similarities for {len(medoids)} clusters, embedding shape: {all_embeddings.shape}")

            # Compute pairwise similarities (all vs all)
            # similarities[i, j] = similarity between medoids[i] and medoids[j]
            similarities = descriptor.compute_similarities(all_embeddings, all_embeddings)

            logger.info(f"Computed similarity matrix shape: {similarities.shape}")

            # Build ranked lists for each cluster
            cluster_similarities = {}
            skipped_cross_flank = 0

            for i, source_medoid in enumerate(medoids):
                source_cluster_id = source_medoid["cluster_id"]

                # Get similarities to all other clusters
                ranked_clusters = []
                for j, target_medoid in enumerate(medoids):
                    if i == j:  # Skip self
                        continue

                    # Never offer a cross-flank pair, same rule as get_outlier_suggestions: unknown
                    # flank (NULL, non-tiger) is never filtered. Applied before the top-k cut.
                    if source_medoid["flank"] and target_medoid["flank"] and source_medoid["flank"] != target_medoid["flank"]:
                        skipped_cross_flank += 1
                        continue

                    ranked_clusters.append({
                        "cluster_id": target_medoid["cluster_id"],
                        "image_id": target_medoid["shown_image_id"],      # picture shown: chosen representative or medoid
                        "image_path": target_medoid["shown_image_path"],
                        "medoid_image_id": target_medoid["image_id"],     # computed medoid: what feedback rows refer to
                        "similarity": float(similarities[i, j])
                    })

                # Sort by similarity (descending)
                ranked_clusters.sort(key=lambda x: x["similarity"], reverse=True)

                # Apply top_k filter
                if top_k and top_k > 0:
                    ranked_clusters = ranked_clusters[:top_k]

                cluster_similarities[source_cluster_id] = ranked_clusters

                if ranked_clusters:
                    logger.info(f"Cluster {source_cluster_id}: Top similar cluster is {ranked_clusters[0]['cluster_id']} with similarity {ranked_clusters[0]['similarity']:.3f}")

            logger.info(f"Successfully computed similarities for {len(cluster_similarities)} clusters "
                        f"({skipped_cross_flank} cross-flank pairs skipped)")

            return {
                "session_id": session_id,
                "iteration": latest_iteration,
                "cluster_similarities": cluster_similarities,
                "total_clusters": len(medoids)
            }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error computing cluster similarities: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()


@router.get("/download-clustering-results/{session_id}")
async def download_clustering_results(
    session_id: str,
    iteration: Optional[int] = None,
    user_id: int = Depends(get_current_user)
):
    """Download clustering results as JSON"""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify ownership
            cur.execute(
                "SELECT processing_status, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            session_data = cur.fetchone()
            if not session_data:
                raise HTTPException(status_code=404, detail="Session not found")

            status, is_clustering = session_data
            if not is_clustering:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")
            if status != 'completed':
                raise HTTPException(status_code=400, detail="Processing not completed")

            # Get iteration
            if iteration is None:
                cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (session_id,))
                iteration = cur.fetchone()[0]

            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")

            # Get clustering results: one row per image (suggestion rows excluded)
            cur.execute("""
                SELECT ca.cluster_label, ca.image_id, ca.is_medoid, ac.cropped_image_path
                FROM cluster_assignments ca
                JOIN uploaded_images ui ON ca.image_id = ui.id
                JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
                WHERE ca.session_id = %s AND ca.iteration = %s
                  AND NOT COALESCE(ca.is_outlier_suggestion, FALSE)
                ORDER BY ca.cluster_label, ca.is_medoid DESC, ca.image_id
            """, (session_id, iteration))

            rows = cur.fetchall()
            confirmed = confirmed_suggestions(cur, session_id, iteration)
            no_detection = _no_detection_images(cur, session_id)   # original paths, never clustered
            finalized = _finalized_labels(cur, session_id)        # {label: gender}; is_finalized / gender per cluster

            # Group by cluster
            clusters = {}
            outliers = []

            for cluster_label, image_id, is_medoid, image_path in rows:
                cluster_label = confirmed.get(image_id, cluster_label)   # confirmed outlier -> its cluster
                if cluster_label == -1:
                    outliers.append({"id": image_id, "path": image_path})
                else:
                    if cluster_label not in clusters:
                        clusters[cluster_label] = {
                            "cluster_id": cluster_label,
                            "is_finalized": cluster_label in finalized,
                            "gender": finalized.get(cluster_label),
                            "medoid": None,
                            "images": []
                        }

                    if is_medoid:
                        clusters[cluster_label]["medoid"] = image_path

                    clusters[cluster_label]["images"].append({
                        "id": image_id,
                        "path": image_path
                    })
            
            clusters = {k:v for k, v in clusters.items() if len(v['images'])> 1}

            result = {
                "session_id": session_id,
                "iteration": iteration,
                "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "total_images": len(rows),
                "num_clusters": len(clusters),
                "num_finalized_clusters": sum(1 for c in clusters.values() if c["is_finalized"]),
                "num_outliers": len(outliers),
                "num_no_detection": len(no_detection),
                "clusters": list(clusters.values()),
                "outliers": outliers,
                # MegaDetector found no animal: not clustered, not counted in total_images;
                # path is the uploaded original (there is no crop)
                "no_detection": [{"id": image_id, "path": image_path} for image_id, image_path in no_detection]
            }

            # Return as JSON file
            json_str = json.dumps(result, indent=2)
            return StreamingResponse(
                iter([json_str]),
                media_type="application/json",
                headers={"Content-Disposition": f"attachment; filename=clustering_results_{session_id}_iter{iteration}.json"}
            )

    finally:
        if conn:
            conn.close()


@router.get("/download-clustering-images/{session_id}")
async def download_clustering_images(
    session_id: str,
    iteration: Optional[int] = None,
    user_id: int = Depends(get_current_user)
):
    """
    Download clustering results as ZIP with original images organized by cluster directories.

    Structure:
    - Tiger_<n>_<G>_<L|R>/ per finalised cluster: G the gender letter (M F L C U, omitted when unset),
      L|R the medoid's flank (omitted when it has none, e.g. non-tiger species); the same naming for
      the other clusters, nested under Nonfinalized/ (never a gender letter there)
    - Unknowns/ for outliers, No_detection/ for uploads without an animal
    - manifest.json with metadata

    Uses streaming for memory efficiency with large datasets (5k+ images).
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            # Verify ownership and clustering mode
            cur.execute(
                "SELECT processing_status, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            session_data = cur.fetchone()
            if not session_data:
                raise HTTPException(status_code=404, detail="Session not found")

            status, is_clustering = session_data
            if not is_clustering:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")
            if status != 'completed':
                raise HTTPException(status_code=400, detail="Processing not completed")

            # Get iteration
            if iteration is None:
                cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (session_id,))
                iteration = cur.fetchone()[0]

            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")

            # Get cluster assignments with ORIGINAL image paths: one row per image
            # (suggestion rows excluded; a confirmed suggestion is re-labelled below)
            cur.execute("""
                SELECT ca.cluster_label, ui.image_path, ui.id
                FROM cluster_assignments ca
                JOIN uploaded_images ui ON ca.image_id = ui.id
                WHERE ca.session_id = %s AND ca.iteration = %s
                  AND NOT COALESCE(ca.is_outlier_suggestion, FALSE)
                ORDER BY ca.cluster_label, ui.id
            """, (session_id, iteration))

            rows = cur.fetchall()
            confirmed = confirmed_suggestions(cur, session_id, iteration)
            no_detection = _no_detection_images(cur, session_id)
            dir_names = _cluster_dir_names(cur, session_id, iteration)   # Tiger_<n>_L / _R by medoid flank
            finalized = _finalized_labels(cur, session_id)                # finalised at the root, the rest under Nonfinalized/

            if not rows:
                raise HTTPException(status_code=404, detail="No images found in clustering results")

        # Organize images by cluster
        clusters = {}  # {cluster_label: [(image_path, image_id), ...]}

        for cluster_label, image_path, image_id in rows:
            cluster_label = confirmed.get(image_id, cluster_label)   # confirmed outlier -> its representative's folder
            if cluster_label not in clusters:
                clusters[cluster_label] = []
            clusters[cluster_label].append((image_path, image_id))

        def archive_dir(cluster_label):
            """Folder of a cluster inside the zip: Unknowns for outliers; Tiger_<n>_<G>_<L|R> at the root for a
            finalised cluster, the same naming under Nonfinalized/ otherwise."""
            if cluster_label == -1:
                return "Unknowns"
            name = dir_names.get(cluster_label, f"Tiger_{cluster_label}")
            return name if cluster_label in finalized else f"Nonfinalized/{name}"

        # Calculate total file size for Content-Length header
        session_dir = os.path.join(UPLOAD_DIR, "reid", session_id)
        total_size = 0
        file_list = []  # [(archive_path, full_path, file_size), ...]

        for cluster_label, images in clusters.items():
            dir_name = archive_dir(cluster_label)

            for image_path, image_id in images:
                full_path = os.path.join(session_dir, image_path)
                if os.path.exists(full_path):
                    file_size = os.path.getsize(full_path)
                    total_size += file_size

                    # Use original filename
                    filename = os.path.basename(image_path)
                    archive_path = f"{dir_name}/{filename}"

                    file_list.append((archive_path, full_path, file_size))
                else:
                    logger.warning(f"Image not found: {full_path}")

        # Images MegaDetector found no animal in: never clustered, so they get their own folder
        for image_id, image_path in no_detection:
            full_path = os.path.join(session_dir, image_path)
            if os.path.exists(full_path):
                file_size = os.path.getsize(full_path)
                total_size += file_size
                file_list.append((f"No_detection/{os.path.basename(image_path)}", full_path, file_size))
            else:
                logger.warning(f"Image not found: {full_path}")

        # Create manifest
        manifest = {
            "session_id": session_id,
            "iteration": iteration,
            "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "total_images": len(file_list),          # every file in the zip, No_detection included
            "no_detection_images": len(no_detection),
            "finalized_clusters": sum(1 for label in clusters if label != -1 and label in finalized),
            "nonfinalized_clusters": sum(1 for label in clusters if label != -1 and label not in finalized),
            "genders": {},     # finalised folder -> gender label (null when not set)
            "clusters": {}     # folder -> number of images (Nonfinalized/... for clusters not finalised)
        }

        for cluster_label, images in clusters.items():
            dir_name = archive_dir(cluster_label)
            manifest["clusters"][dir_name] = len(images)
            if cluster_label != -1 and cluster_label in finalized:
                manifest["genders"][dir_name] = finalized[cluster_label]

        manifest_json = json.dumps(manifest, indent=2)
        manifest_size = len(manifest_json.encode('utf-8'))

        logger.info(f"Preparing ZIP download for session {session_id}: {len(file_list)} images, ~{total_size / (1024*1024):.1f} MB")

        # Create streaming ZIP generator
        def generate_zip():
            """Generator that yields ZIP file chunks"""
            import io

            # Create ZIP file in memory buffer
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_STORED) as zf:
                # Add manifest first
                zf.writestr("manifest.json", manifest_json)

                # Yield what we have so far
                zip_buffer.seek(0)
                yield zip_buffer.read()
                zip_buffer.seek(0)
                zip_buffer.truncate()

                # Add images one by one
                for i, (archive_path, full_path, file_size) in enumerate(file_list):
                    try:
                        with open(full_path, 'rb') as f:
                            zf.writestr(archive_path, f.read())

                        # Yield chunks periodically to keep connection alive
                        # and allow browser to show progress
                        if (i + 1) % 50 == 0:  # Every 50 files
                            zip_buffer.seek(0)
                            chunk = zip_buffer.read()
                            if chunk:
                                yield chunk
                            zip_buffer.seek(0)
                            zip_buffer.truncate()

                    except Exception as e:
                        logger.error(f"Error adding {full_path} to ZIP: {e}")
                        continue

            # Yield any remaining data
            zip_buffer.seek(0)
            final_chunk = zip_buffer.read()
            if final_chunk:
                yield final_chunk

        # For proper streaming, we need to create the ZIP differently
        # Using a simpler approach that works better with StreamingResponse

        def generate_zip_simple():
            """Generate complete ZIP and yield in chunks"""
            zip_buffer = io.BytesIO()

            with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_STORED) as zf:
                # Add manifest
                zf.writestr("manifest.json", manifest_json)

                # Add all images
                for archive_path, full_path, file_size in file_list:
                    try:
                        zf.write(full_path, archive_path)
                    except Exception as e:
                        logger.error(f"Error adding {full_path} to ZIP: {e}")
                        continue

            # Get the complete ZIP
            zip_buffer.seek(0)

            # Yield in 1MB chunks for streaming
            chunk_size = 1024 * 1024  # 1MB
            while True:
                chunk = zip_buffer.read(chunk_size)
                if not chunk:
                    break
                yield chunk

        # Return streaming response
        # Note: Not setting Content-Length as ZIP size is hard to predict exactly
        # Browser will show bytes downloaded instead of percentage
        return StreamingResponse(
            generate_zip_simple(),
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=clustering_results_{session_id}_iter{iteration}.zip",
                "X-Total-Images": str(len(file_list)),
                "X-Total-Clusters": str(len([c for c in clusters.keys() if c != -1]))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Download clustering images error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()


@router.get("/download-representatives/{session_id}")
async def download_representatives(
    session_id: str,
    iteration: Optional[int] = None,
    user_id: int = Depends(get_current_user)
):
    """One original photo per finalised cluster, the representative, in a flat zip named
    Tiger_<cluster>_<G>_<L|R>_<file> (G the gender letter, L|R the medoid's flank, each omitted when absent;
    the same prefix as the images zip's folder). Clusters not finalised are not included."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT processing_status, clustering_mode FROM reid_sessions WHERE id = %s AND user_id = %s",
                (session_id, user_id)
            )
            session_data = cur.fetchone()
            if not session_data:
                raise HTTPException(status_code=404, detail="Session not found")
            status, is_clustering = session_data
            if not is_clustering:
                raise HTTPException(status_code=400, detail="Session is not in clustering mode")
            if status != 'completed':
                raise HTTPException(status_code=400, detail="Processing not completed")

            if iteration is None:
                cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (session_id,))
                iteration = cur.fetchone()[0]
            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")

            # One row per finalised cluster: the user's chosen representative while valid, else the medoid
            reps, _ = _representatives(cur, session_id, iteration)
            dir_names = _cluster_dir_names(cur, session_id, iteration)   # Tiger_<n>_L / _R by medoid flank
            finalized = _finalized_labels(cur, session_id)
            shown = {label: r["shown"] for label, r in reps.items() if label in finalized}
            path_of = {}
            if shown:
                cur.execute("SELECT id, image_path FROM uploaded_images WHERE id = ANY(%s)",
                            (list(shown.values()),))
                path_of = dict(cur.fetchall())
            rows = [(label, path_of[image_id]) for label, image_id in sorted(shown.items()) if image_id in path_of]

        if not rows:
            raise HTTPException(status_code=404, detail="No finalised clusters; finalise a cluster first")

        session_dir = os.path.join(UPLOAD_DIR, "reid", session_id)
        zip_buffer = io.BytesIO()
        added = 0
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_STORED) as zf:
            for cluster_label, image_path in rows:
                full_path = os.path.join(session_dir, image_path)
                if not os.path.exists(full_path):
                    logger.warning(f"Representative image not found: {full_path}")
                    continue
                prefix = dir_names.get(cluster_label, f"Tiger_{cluster_label}")
                zf.write(full_path, f"{prefix}_{os.path.basename(image_path)}")
                added += 1
        zip_buffer.seek(0)

        logger.info(f"Representatives zip for session {session_id} iteration {iteration}: {added} files")
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=representatives_{session_id}_iter{iteration}.zip",
                "X-Total-Clusters": str(added)
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Download representatives error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()