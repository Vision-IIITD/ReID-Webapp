import os
import re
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

MAX_FILE_SIZE = 5 * 1024 * 1024 * 1024  # 1 GB , to limit the file size upload

# Word the image downloads append to a cluster's folder (Tiger_<n>_Left/) and representative file
# prefix (Tiger_<n>_Left_<file>), from the computed medoid's flank: the flank the suggestion filter
# and the merge view already treat as the cluster's. NULL flank -> no suffix.
FLANK_LETTER = {"left": "Left", "right": "Right"}

# Labels a finalised cluster may carry in finalized_clusters.gender (POST /cluster-gender); NULL = not set
CLUSTER_GENDERS = ["Male", "Female", "Lactating Female", "Cub", "Unknown"]

# Letter after the cluster number in download names (Tiger_<n>_<G>_<Left|Right>), from finalized_clusters.gender;
# no gender (unset, or cluster not finalised) -> no letter
GENDER_LETTER = {"Male": "M", "Female": "F", "Lactating Female": "L", "Cub": "C", "Unknown": "U"}

# Local ID Matching (GET / POST /local-match): the source its cluster_feedback rows carry, and how many
# ranked candidates the listing sends per finalised cluster (the page shows the first few of them).
# None = no cap, every eligible outlier is sent; a number brings the cap back (it was 100)
LOCAL_MATCH_SOURCE = 'local_match'
LOCAL_MATCH_CANDIDATES_SENT = None

# Local ID Matching lists the outliers from the medoid's camera station first. A camera-trap file name
# starts with its camera code, "<station number><A|B>_" (23B_P322.jpg: station 23, camera B); both
# cameras of a station count as that station. LOCAL_MATCH_SIDE_SENT: places each side of the list has,
# the same station and the rest, while LOCAL_MATCH_CANDIDATES_SENT is a number; a side with fewer
# leaves its places to the other
CAMERA_CODE = re.compile(r'^(\d+)[AB]_')
LOCAL_MATCH_SIDE_SENT = 50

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
    """Create folder structure for session: originals/query and crops"""
    folder_path = os.path.join(UPLOAD_DIR, "reid", session_id)
    os.makedirs(os.path.join(folder_path, "originals", "query"), exist_ok=True)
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
    query_set: UploadFile = File(...),
    query_pre_cropped: bool = Form(False),
    clear_previous: bool = Form(False),
    consent: bool = Form(True),
    feature_model: str = Form("megadescriptor"),  # New parameter for model selection, check ..
    clustering_mode: bool = Form(False), 
    user_id: int = Depends(get_current_user)
):
    """Upload ReID images"""

    logger.info(f"Upload request - Species: {species_id}, Model: {feature_model}, Clustering: {clustering_mode}")

    # Validate model choice
    if feature_model not in ["megadescriptor", "miewid"]:
        raise HTTPException(status_code=400, detail="Invalid feature model. Must be 'megadescriptor' or 'miewid'")

    # Matching mode has no pipeline since the old one was removed (2026-11); Global ID Matching will replace it
    if not clustering_mode:
        raise HTTPException(status_code=400, detail="Matching mode is not available yet; use Clustering Mode")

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
            detail="Query set file exceeds the 5GB size limit"
        )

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
                   (id, user_id, species_id, query_pre_cropped,
                    consent, processing_status, feature_model, clustering_mode)
                   VALUES (%s, %s, %s, %s, %s, 'uploading', %s, %s)""",
                (session_id, user_id, species_id,
                 query_pre_cropped, consent, feature_model, clustering_mode)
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
        
        logger.info(f"Extracting query set: {query_set.filename}, {(query_set.size or 0) / 1e6:.0f} MB; "
                    f"free disk {shutil.disk_usage(folder_path).free / 1e9:.1f} GB")
        query_files = extract_archive(query_set, query_originals_path)
        if not query_files:
            raise HTTPException(status_code=400, detail="No images found in query archive")
        logger.info(f"Extracted {len(query_files)} query images")
        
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
            "SELECT processing_status, progress_percentage, clustering_mode, frozen_at, frozen_first_label "
            "FROM reid_sessions WHERE id = %s AND user_id = %s",
            (session_id, user_id)
        )
        session_data = cur.fetchone()
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")

        status, progress, is_clustering, frozen_at, frozen_first_label = session_data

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

            # A cluster with a single image is left out, except the identities Freeze created
            # (numbered frozen_first_label or above): those are shown, one image or not
            clusters = {k: v for k, v in clusters.items()
                        if len(v['images']) > 1 or (frozen_first_label is not None and k >= frozen_first_label)}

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

            # Outliers that "yes" answers tie to an image of some cluster: the next recluster moves them
            # into it. The page asks for that recluster before an image download when Local ID Matching
            # placed an image in this round.
            linked_outliers = len(_linked_outliers(_LocalMatchState(cur, session_id, latest_iteration)))

            return {
                "session_id": session_id,
                "processing_status": status,
                "progress_percentage": progress,
                "clustering_mode": True,
                "iteration": latest_iteration,
                "frozen": frozen_at is not None,                 # identities frozen (POST /freeze-identities)
                "frozen_first_label": frozen_first_label,        # clusters numbered at or above it are the new identities
                "clusters": clusters_list,
                "summary": {
                    "total_clusters": total_clusters,
                    "total_images": total_images,
                    "total_outliers": total_outliers,
                    "images_in_clusters": total_images_in_clusters,
                    "finalized_clusters": sum(1 for c in clusters_list if c["is_finalized"]),
                    "linked_outliers": linked_outliers
                }
            }

        # Matching sessions: the old matching pipeline was removed (2026-11); Global ID Matching will replace it
        raise HTTPException(status_code=400, detail="Matching sessions are no longer supported")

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


@router.get("/images/{session_id}/{image_path:path}")
async def get_image(session_id: str, image_path: str, user_id: int = Depends(get_current_user)):
   """Get session image"""
   conn = get_db_connection()
   
   # Verify ownership
   with conn.cursor() as cur:
       # Check if user owns the session
       cur.execute("SELECT id FROM reid_sessions WHERE id = %s AND user_id = %s", (session_id, user_id))
       user_owns_session = cur.fetchone() is not None

       if not user_owns_session:
           raise HTTPException(status_code=403, detail="Access denied")
   
   file_path = os.path.join(UPLOAD_DIR, "reid", session_id, image_path)
   
   if not os.path.exists(file_path):
       raise HTTPException(status_code=404, detail="Image not found")
   
   return FileResponse(file_path)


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
    representative must-links POST /merge-clusters writes, 'local_match' for the must-link a Local ID
    Matching select writes (lock rows use 'finalize', written elsewhere).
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


def _refuse_if_frozen(cur, session_id):
    """409 when the session's identities are frozen (POST /freeze-identities sets reid_sessions.frozen_at).
    A frozen session takes no more answers, reclustering, merging or Local ID Matching; finalising,
    gender, the chosen representative and the downloads stay available."""
    cur.execute("SELECT frozen_at FROM reid_sessions WHERE id = %s", (session_id,))
    row = cur.fetchone()
    if row and row[0] is not None:
        raise HTTPException(
            status_code=409,
            detail="The identities of this session are frozen; it takes no more answers, reclustering, merging or matching"
        )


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
    """{cluster_label: "Tiger_<n>[_<G>][_<Left|Right>]"} for the clusters of `iteration`: G the finalised cluster's
    gender letter (GENDER_LETTER; none when unset or not finalised), Left|Right the computed medoid's flank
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

            _refuse_if_frozen(cur, request.session_id)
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


class ClusterFeedbackUndoRequest(BaseModel):
    session_id: str
    image_id: int
    medoid_id: int


@router.post("/cluster-feedback-undo")
async def undo_feedback(
    request: ClusterFeedbackUndoRequest,
    user_id: int = Depends(get_current_user)
):
    """Undo one answer the user gave in the round on screen: a second click on the lit tick or cross
    in the results grid. Deletes exactly one cluster_feedback row, the one for this pair of images
    (either direction), and only when it carries the latest iteration and source 'user'. Lock rows,
    merge rows, Local ID Matching rows and answers of earlier rounds can never match. Anything but
    exactly one matching row deletes nothing.

    This is the only place that deletes an answer on its own. The statement is kept inside this route
    on purpose, so that nothing else can call it. Returns the session's rows for the page to mirror."""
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

            _refuse_if_frozen(cur, request.session_id)
            cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (request.session_id,))
            iteration = cur.fetchone()[0]
            if iteration is None:
                raise HTTPException(status_code=404, detail="No clustering results found")
            # A finalised cluster takes no answers, so none is taken back either (the test save_feedback makes)
            finalized = _finalized_labels(cur, request.session_id)
            if finalized:
                cur.execute("""
                    SELECT cluster_label FROM cluster_assignments
                    WHERE session_id = %s AND iteration = %s AND is_medoid = TRUE
                      AND cluster_label = ANY(%s) AND image_id = %s
                    LIMIT 1
                """, (request.session_id, iteration, list(finalized), request.medoid_id))
                hit = cur.fetchone()
                if hit:
                    raise HTTPException(status_code=400, detail=f"Cluster {hit[0]} is finalised and takes no more answers")

            cur.execute("""
                DELETE FROM cluster_feedback
                WHERE session_id = %s AND iteration = %s AND COALESCE(source, 'user') = 'user'
                  AND ((image_id = %s AND medoid_id = %s) OR (image_id = %s AND medoid_id = %s))
                RETURNING is_correct
            """, (request.session_id, iteration,
                  request.image_id, request.medoid_id, request.medoid_id, request.image_id))
            deleted = cur.fetchall()
            if len(deleted) != 1:
                conn.rollback()
                raise HTTPException(status_code=409,
                                    detail="No answer of this round to undo for this image; reload the page")
            rows = _session_feedback_rows(cur, request.session_id)
        conn.commit()
        logger.info(f"Feedback undone: image {request.image_id} / medoid {request.medoid_id} of session "
                    f"{request.session_id}, iteration {iteration} (was {'yes' if deleted[0][0] else 'no'})")
        return {"undone": 1, "feedback": rows}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Undoing cluster feedback failed: {e}", exc_info=True)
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
    claimed = False     # set once this request has moved the session to 'processing'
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

            _refuse_if_frozen(cur, request.session_id)

            # Get latest iteration
            cur.execute("""
                SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s
            """, (request.session_id,))
            current_iteration = cur.fetchone()[0] or 0
            next_iteration = current_iteration + 1

            # Feedback is already stored, one row per click (POST /cluster-feedback); nothing is
            # rewritten here, so each row keeps the iteration it was given in.

            # Claim the session: 'completed' -> 'processing', at once, before the background task starts
            # (the page polls right away). Only one recluster may run per session: a second one would
            # read the same latest iteration and store every row of the new round twice, which breaks
            # the session for good. No row changed means it is not 'completed': a recluster or the
            # upload pipeline is still running.
            cur.execute(
                "UPDATE reid_sessions SET processing_status = 'processing' "
                "WHERE id = %s AND processing_status = 'completed'",
                (request.session_id,)
            )
            if cur.rowcount != 1:
                conn.rollback()
                raise HTTPException(status_code=409,
                                    detail="This session is already being processed; wait for it to finish, then recluster")
            conn.commit()
            claimed = True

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

            n_lock = 0   # must-links written by finalising, merging or Local ID Matching, one count below
            for img_id, medoid_id, is_correct, source in all_feedback:
                if img_id not in id_to_idx or medoid_id not in id_to_idx:
                    logger.warning(f"Skipping feedback: img_id={img_id} or medoid_id={medoid_id} not in mapping")
                    continue

                img_idx = id_to_idx[img_id]
                medoid_idx = id_to_idx[medoid_id]

                if is_correct and source in ('finalize', 'merge', LOCAL_MATCH_SOURCE):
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
            logger.info(f"Added {n_lock} ML pairs from finalised clusters, merges and Local ID Matching")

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
            if claimed:
                # Nothing was started: give the session back, or it would stay at 'processing'
                try:
                    with conn.cursor() as cur:
                        cur.execute(
                            "UPDATE reid_sessions SET processing_status = 'completed' "
                            "WHERE id = %s AND processing_status = 'processing'",
                            (request.session_id,)
                        )
                    conn.commit()
                except Exception:
                    pass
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
        # The previous round is intact (a round's rows are stored in one commit), so the session goes
        # back to 'completed' and stays usable. 'failed' would lock it out of its results page for good.
        logger.error(f"Recluster of session {session_id} to iteration {iteration} failed; "
                     f"the session stays at its previous round")
        try:
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute("UPDATE reid_sessions SET processing_status = 'completed' WHERE id = %s", (session_id,))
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

            _refuse_if_frozen(cur, request.session_id)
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


# ========== LOCAL ID MATCHING ==========
# Outliers of the latest iteration are offered under the finalised clusters, ranked by similarity to
# each cluster's medoid. A select places the outlier in the cluster at once (label UPDATE in the
# latest iteration) and writes a must-link row to the medoid (source = LOCAL_MATCH_SOURCE); a deselect
# reverses both. A reject only hides the outlier from that cluster's row (table local_match_rejections):
# it writes no feedback row and constrains nothing. Nothing here writes a cannot-link or runs a recluster.
# Within a cluster's list, the outliers photographed at the medoid's camera station come first (_station_of).

def _local_match_guard(cur, session_id, user_id):
    """Checks shared by the Local ID Matching routes; returns the latest iteration.

    The session must be the user's, in clustering mode, not mid-recluster and not frozen, and its latest
    iteration must hold no suggestion rows: a session last reclustered while outlier suggestions
    were still generated shows them with a tick, and that tick could tie an image placed here to a
    second cluster. One recluster removes them."""
    cur.execute(
        "SELECT clustering_mode, processing_status FROM reid_sessions WHERE id = %s AND user_id = %s",
        (session_id, user_id)
    )
    session = cur.fetchone()
    if not session:
        raise HTTPException(status_code=403, detail="Access denied")
    if not session[0]:
        raise HTTPException(status_code=400, detail="Session is not in clustering mode")
    if session[1] != 'completed':
        raise HTTPException(status_code=409, detail="The session is being processed; try again when it has finished")
    _refuse_if_frozen(cur, session_id)
    cur.execute("SELECT MAX(iteration) FROM cluster_assignments WHERE session_id = %s", (session_id,))
    iteration = cur.fetchone()[0]
    if iteration is None:
        raise HTTPException(status_code=404, detail="No clustering results found")
    cur.execute("""
        SELECT 1 FROM cluster_assignments
        WHERE session_id = %s AND iteration = %s AND is_outlier_suggestion = TRUE
        LIMIT 1
    """, (session_id, iteration))
    if cur.fetchone():
        raise HTTPException(
            status_code=400,
            detail="This session still shows suggested outliers from an earlier version. "
                   "Recluster once, then open Local ID Matching."
        )
    return iteration


class _LocalMatchState:
    """A session's latest iteration as the Local ID Matching checks see it; read once per request.

    chain(image): the image's must-link component over the "yes" rows of every source, widened by
    one link between each finalised cluster's medoid and every image labelled with that cluster
    (the lock rows normally give exactly that; the check must not depend on them). An image with no
    link is its own chain. For a finalised cluster, chain(medoid) is the cluster's side."""

    def __init__(self, cur, session_id, iteration):
        cur.execute("""
            SELECT image_id, cluster_label, is_medoid, similarity_to_medoid FROM cluster_assignments
            WHERE session_id = %s AND iteration = %s AND NOT COALESCE(is_outlier_suggestion, FALSE)
        """, (session_id, iteration))
        self.label_of, self.medoid_of, self.similarity_of = {}, {}, {}
        for image_id, label, is_medoid, similarity in cur.fetchall():
            self.label_of[image_id] = label
            self.similarity_of[image_id] = similarity
            if is_medoid and label >= 0:
                self.medoid_of[label] = image_id

        finalized = _finalized_labels(cur, session_id)
        self.final_labels = sorted(label for label in finalized if label in self.medoid_of)
        final = set(self.final_labels)

        cur.execute("""
            SELECT ui.id, ac.flank FROM uploaded_images ui
            JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
            WHERE ui.session_id = %s AND ac.detection_confidence > 0
        """, (session_id,))
        self.flank_of = dict(cur.fetchall())

        cur.execute("SELECT image_id, medoid_id, is_correct, source FROM cluster_feedback WHERE session_id = %s",
                    (session_id,))
        self.rows = cur.fetchall()
        # Images placed by Local ID Matching: they hold a "yes" row of that source as image_id
        self.placed = {a for a, b, ok, source in self.rows if ok and source == LOCAL_MATCH_SOURCE}

        # Rejects: {cluster_label: {image_ids}}. A hide list for that cluster's row, never a constraint
        cur.execute("SELECT cluster_label, image_id FROM local_match_rejections WHERE session_id = %s",
                    (session_id,))
        self.rejected = {}
        for label, image_id in cur.fetchall():
            self.rejected.setdefault(label, set()).add(image_id)

        self.links = nx.Graph()                                  # the "yes" rows, nothing else
        self.links.add_edges_from((a, b) for a, b, ok, _ in self.rows if ok)
        sides = self.links.copy()
        for image_id, label in self.label_of.items():
            if label in final and image_id != self.medoid_of[label]:
                sides.add_edge(image_id, self.medoid_of[label])
        self._chain = {n: i for i, comp in enumerate(nx.connected_components(sides)) for n in comp}
        # Chains that hold an image of some cluster, and pairs of chains kept apart by a "no" answer
        # given on the clustering page (Local ID Matching itself writes no "no" rows)
        self._clustered = {self._chain[n] for n in self._chain if self.label_of.get(n, -1) >= 0}
        self._apart = set()
        for a, b, ok, _ in self.rows:
            if not ok and self.chain(a) != self.chain(b):
                self._apart.add(frozenset((self.chain(a), self.chain(b))))

    def chain(self, image_id):
        return self._chain.get(image_id, ('alone', image_id))

    def refusal(self, image_id, label):
        """Why the outlier may not join the finalised cluster `label`, or None when it may.

        Rule 1: no "no" answer with one end in the outlier's chain and the other in the cluster's side.
        Rule 2: an outlier whose chain already reaches a cluster may join that cluster only."""
        mine, theirs = self.chain(image_id), self.chain(self.medoid_of[label])
        if mine == theirs:
            return None                                          # already tied to this cluster by earlier answers
        if mine in self._clustered:
            return "it is already linked to another cluster by earlier answers"
        if frozenset((mine, theirs)) in self._apart:
            return "an earlier 'no' keeps it, or an image linked to it, apart from this cluster"
        return None

    def linked_in_cluster(self, image_id, label):
        """Other images labelled `label` that the image stays must-linked to once its own Local ID
        Matching "yes" row is set aside. Non-empty means the next recluster would bring it back."""
        links = self.links.copy()
        links.remove_edges_from((a, b) for a, b, ok, source in self.rows
                                if ok and source == LOCAL_MATCH_SOURCE and a == image_id)
        if image_id not in links:
            return []
        return sorted(n for n in nx.node_connected_component(links, image_id)
                      if n != image_id and self.label_of.get(n, -1) == label)

    def removable(self, image_id, label):
        return image_id != self.medoid_of.get(label) and not self.linked_in_cluster(image_id, label)

    def blocked(self):
        """{cluster_label: [image_ids]}: outliers a rule keeps out of that cluster's row. Only an
        outlier that appears in some feedback row can be blocked; every other outlier is alone."""
        seen = {n for a, b, _, _ in self.rows for n in (a, b)}
        outliers = sorted(n for n in seen if self.label_of.get(n) == -1)
        result = {}
        for label in self.final_labels:
            ids = [n for n in outliers if self.refusal(n, label)]
            if ids:
                result[label] = ids
        return result


def _linked_outliers(state):
    """Outliers of the latest iteration whose "yes" chain holds an image of some cluster: the next
    recluster moves them into it. `state` is a _LocalMatchState."""
    return sorted(n for n, label in state.label_of.items()
                  if label == -1 and state.chain(n) in state._clustered)


def _local_match_features(cur, session_id):
    """(features or None, {image_id: row}) with the positional ORDER BY ui.id mapping every other
    reader of features.npy uses. The file holds raw embeddings: normalise before any dot product."""
    cur.execute("""
        SELECT ui.id, ROW_NUMBER() OVER (ORDER BY ui.id) - 1 AS idx
        FROM uploaded_images ui
        JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
        WHERE ui.session_id = %s AND ac.detection_confidence > 0
        ORDER BY ui.id
    """, (session_id,))
    id_to_idx = {row[0]: row[1] for row in cur.fetchall()}
    features_path = os.path.join(REID_UPLOAD_DIR, session_id, "features.npy")
    if not os.path.exists(features_path):
        logger.error(f"Features file not found: {features_path}")
        return None, id_to_idx
    features = np.load(features_path, mmap_mode='r')
    return features, {i: idx for i, idx in id_to_idx.items() if idx < features.shape[0]}


def _unit_rows(features, rows):
    """The given rows of the raw feature matrix as float64 unit vectors."""
    block = np.asarray(features[np.asarray(rows, dtype=np.intp)], dtype=np.float64).reshape(len(rows), -1)
    return block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)


def _station_of(image_path):
    """Station number from the camera code at the start of the file name
    ("originals/query/23B_P322.jpg" -> 23), or None when the name does not start with one."""
    match = CAMERA_CODE.match(os.path.basename(image_path or ''))
    return int(match.group(1)) if match else None


def _local_match_payload(cur, session_id, iteration, state, with_candidates):
    """What the page needs: per finalised cluster the images matched to it, the outliers a rule
    keeps out of its row and the outliers the user rejected for it; with `with_candidates` also
    its ranked candidates (outliers from the medoid's camera station first, then the rest, each by
    falling similarity) and the display data of every listed image."""
    matched = {label: [] for label in state.final_labels}
    for image_id in sorted(state.placed):
        label = state.label_of.get(image_id, -1)
        if label in matched and image_id != state.medoid_of[label]:
            matched[label].append({
                "image_id": image_id,
                "similarity": state.similarity_of.get(image_id),
                "removable": state.removable(image_id, label)
            })
    payload = {
        "session_id": session_id,
        "iteration": iteration,
        "matched": matched,
        "blocked": state.blocked(),
        "rejected": {label: sorted(state.rejected[label])
                     for label in state.final_labels if state.rejected.get(label)}
    }
    if not with_candidates:
        return payload

    candidates = {label: [] for label in state.final_labels}
    features, id_to_idx = _local_match_features(cur, session_id)
    outliers = sorted(i for i, label in state.label_of.items() if label == -1 and i in id_to_idx)
    if features is not None and outliers:
        outlier_units = _unit_rows(features, [id_to_idx[i] for i in outliers])
        # Camera station of every image, from its file name: outliers from the medoid's station are listed first
        cur.execute("SELECT id, image_path FROM uploaded_images WHERE session_id = %s", (session_id,))
        station_of = {image_id: _station_of(path) for image_id, path in cur.fetchall()}
        cap = LOCAL_MATCH_CANDIDATES_SENT                               # None: no cap
        for label in state.final_labels:
            medoid_id = state.medoid_of[label]
            if medoid_id not in id_to_idx:
                continue
            medoid_unit = _unit_rows(features, [id_to_idx[medoid_id]])[0]
            similarity = (outlier_units @ medoid_unit + 1) / 2          # the scale of similarity_to_medoid
            hidden = set(payload["blocked"].get(label, ())) | state.rejected.get(label, set())
            medoid_flank = state.flank_of.get(medoid_id)
            station = station_of.get(medoid_id)                         # None: the medoid's file name carries no camera code
            same, others = [], []                                       # the medoid's station / the rest, each by falling similarity
            for k in np.argsort(-similarity):
                image_id = outliers[k]
                flank = state.flank_of.get(image_id)
                if flank and medoid_flank and flank != medoid_flank:
                    continue                                            # never across flanks; an unknown flank is not filtered
                if image_id in hidden:
                    continue
                entry = [image_id, round(float(similarity[k]), 4)]
                if station is not None and station_of.get(image_id) == station:
                    same.append(entry)
                else:
                    others.append(entry)
                if cap is not None and len(others) >= cap and (station is None or len(same) >= cap):
                    break
            # Same station first, then the rest. Without a cap every eligible outlier is listed. With one,
            # each side has LOCAL_MATCH_SIDE_SENT places and a side with fewer leaves the rest to the other
            if cap is None:
                candidates[label] = same + others
            else:
                n_same = min(len(same), max(LOCAL_MATCH_SIDE_SENT, cap - len(others)))
                candidates[label] = same[:n_same] + others[:cap - n_same]

    listed = sorted({c[0] for rows in candidates.values() for c in rows}
                    | {m["image_id"] for rows in matched.values() for m in rows})
    images = {}
    if listed:
        cur.execute("""
            SELECT ui.id, ac.cropped_image_path, ui.image_path, ac.crop_coordinates
            FROM uploaded_images ui
            JOIN animal_crops ac ON ac.uploaded_image_id = ui.id
            WHERE ui.id = ANY(%s) AND ac.detection_confidence > 0
        """, (listed,))
        for image_id, crop_path, original_path, crop_box in cur.fetchall():
            images[image_id] = {"image_path": crop_path, "original_image_path": original_path, "crop_box": crop_box}
    payload["candidates"] = candidates
    payload["images"] = images
    return payload


@router.get("/local-match/{session_id}")
async def get_local_match(session_id: str, user_id: int = Depends(get_current_user)):
    """Local ID Matching listing: for every finalised cluster of the latest iteration, the outliers
    that may join it (same flank as the medoid, no rule against it), those from the medoid's camera
    station first, ranked by similarity to the medoid, and the images already matched to it. Read-only."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            iteration = _local_match_guard(cur, session_id, user_id)
            state = _LocalMatchState(cur, session_id, iteration)
            return _local_match_payload(cur, session_id, iteration, state, with_candidates=True)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Local match listing failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


class LocalMatchRequest(BaseModel):
    session_id: str
    cluster_label: int       # a finalised cluster of the latest iteration
    image_id: int
    action: str              # 'select' | 'deselect' | 'reject'


@router.post("/local-match")
async def post_local_match(request: LocalMatchRequest, user_id: int = Depends(get_current_user)):
    """One Local ID Matching action on (image, finalised cluster).

    select:   the outlier becomes a member at once (label UPDATE in the latest iteration) and gets a
              must-link row to the cluster's medoid. Refused when a "no" answer would end up inside
              the joined chain, when the image is already linked to another cluster, or across flanks.
    deselect: reverses a select: label back to -1, the image's own Local ID Matching "yes" row deleted.
    reject:   hides the outlier from that cluster's row (local_match_rejections). No feedback row is
              written and nothing is constrained; other clusters still list the image.
    Returns the matched, blocked and rejected sets and the session's feedback rows, for the page to mirror."""
    if request.action not in ('select', 'deselect', 'reject'):
        raise HTTPException(status_code=400, detail="action must be 'select', 'deselect' or 'reject'")
    session_id, label, image_id = request.session_id, request.cluster_label, request.image_id
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            iteration = _local_match_guard(cur, session_id, user_id)
            state = _LocalMatchState(cur, session_id, iteration)
            if label not in state.final_labels:
                raise HTTPException(
                    status_code=400,
                    detail=f"Cluster {label} is not a finalised cluster of the latest iteration; reload the page"
                )
            if image_id not in state.label_of:
                raise HTTPException(status_code=404, detail="Image is not part of this session's clustering")
            medoid_id = state.medoid_of[label]
            current = state.label_of[image_id]

            if request.action == 'select':
                if current != -1:
                    raise HTTPException(status_code=409, detail="Image is no longer an outlier; reload the page")
                flank, medoid_flank = state.flank_of.get(image_id), state.flank_of.get(medoid_id)
                if flank and medoid_flank and flank != medoid_flank:
                    raise HTTPException(status_code=400, detail="Image and cluster are of different flanks")
                reason = state.refusal(image_id, label)
                if reason:
                    logger.warning(f"Local match refused: image {image_id} into cluster {label} "
                                   f"of session {session_id}: {reason}")
                    raise HTTPException(status_code=400,
                                        detail=f"Cannot place this image in Cluster {label}: {reason}")

                similarity = None
                features, id_to_idx = _local_match_features(cur, session_id)
                if features is not None and image_id in id_to_idx and medoid_id in id_to_idx:
                    pair = _unit_rows(features, [id_to_idx[image_id], id_to_idx[medoid_id]])
                    similarity = float((pair[0] @ pair[1] + 1) / 2)

                cur.execute("""
                    UPDATE cluster_assignments SET cluster_label = %s, similarity_to_medoid = %s
                    WHERE session_id = %s AND iteration = %s AND image_id = %s
                      AND NOT COALESCE(is_outlier_suggestion, FALSE) AND cluster_label = -1
                """, (label, similarity, session_id, iteration, image_id))
                if cur.rowcount != 1:
                    conn.rollback()
                    raise HTTPException(status_code=409, detail="Image is no longer an outlier; reload the page")
                # The pair may already hold a "yes" (an answer no recluster applied); it is kept as it is
                if not state.links.has_edge(image_id, medoid_id):
                    save_cluster_feedback(
                        cur, session_id, iteration,
                        [ClusterFeedbackItem(image_id=image_id, medoid_id=medoid_id, is_correct=True)],
                        source=LOCAL_MATCH_SOURCE
                    )
                logger.info(f"Local match: image {image_id} placed in cluster {label} of session {session_id}")

            elif request.action == 'deselect':
                if current != label:
                    raise HTTPException(status_code=409, detail=f"Image is not in Cluster {label}; reload the page")
                if image_id == medoid_id:
                    raise HTTPException(
                        status_code=400,
                        detail="This image is the cluster's representative now and cannot be removed here"
                    )
                if image_id not in state.placed:
                    raise HTTPException(status_code=400, detail="This image was not placed by Local ID Matching")
                linked = state.linked_in_cluster(image_id, label)
                if linked:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Cannot remove: other answers still link this image to image(s) {linked[:5]} "
                               f"of Cluster {label}"
                    )
                cur.execute("""
                    UPDATE cluster_assignments SET cluster_label = -1, similarity_to_medoid = NULL
                    WHERE session_id = %s AND iteration = %s AND image_id = %s
                      AND NOT COALESCE(is_outlier_suggestion, FALSE) AND cluster_label = %s
                      AND NOT COALESCE(is_medoid, FALSE)
                """, (session_id, iteration, image_id, label))
                if cur.rowcount != 1:
                    conn.rollback()
                    raise HTTPException(status_code=409, detail=f"Image is not in Cluster {label}; reload the page")
                cur.execute("""
                    DELETE FROM cluster_feedback
                    WHERE session_id = %s AND source = %s AND is_correct = TRUE AND image_id = %s
                """, (session_id, LOCAL_MATCH_SOURCE, image_id))
                logger.info(f"Local match: image {image_id} removed from cluster {label} of session {session_id}")

            else:   # reject: hide the outlier from this cluster's row; no feedback row, no constraint
                if current != -1:
                    raise HTTPException(status_code=409, detail="Image is no longer an outlier; reload the page")
                cur.execute("""
                    INSERT INTO local_match_rejections (session_id, cluster_label, image_id)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (session_id, cluster_label, image_id) DO NOTHING
                """, (session_id, label, image_id))
                logger.info(f"Local match: image {image_id} hidden from the row of cluster {label} of session {session_id}")

            conn.commit()
            state = _LocalMatchState(cur, session_id, iteration)      # as it is after the write
            payload = _local_match_payload(cur, session_id, iteration, state, with_candidates=False)
            payload["feedback"] = _session_feedback_rows(cur, session_id)
            return payload
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Local match action failed: {e}", exc_info=True)
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


# ========== FREEZE THE IDENTITIES ==========
# The last step of a session: the outliers no cluster claims become identities of their own, and the
# session is closed for answers, reclustering, merging and Local ID Matching. There is no undo.

class FreezeRequest(BaseModel):
    session_id: str
    confirm: bool = False    # false: only count what a freeze would do; true: do it


@router.post("/freeze-identities")
async def freeze_identities(request: FreezeRequest, user_id: int = Depends(get_current_user)):
    """Freeze the identities of a session: every outlier of the latest iteration that no cluster
    claims gets a new cluster number, one per "yes" chain of outliers (an outlier with no "yes" is a
    chain of one). The numbers are written into the latest iteration in place, above every number the
    session has stored; the new clusters are not finalised. A chain that already holds an image of a
    cluster, or holds a "no" between two of its own images, is skipped: its images stay outliers.

    Refused while answers of the round are not reclustered, and while Local ID Matching placed an
    image this round and an outlier is linked to a cluster: recluster first. With confirm = false
    nothing is written and the counts are returned, for the page's confirm text. Afterwards the
    session takes no answers, recluster, merge or matching (_refuse_if_frozen)."""
    session_id = request.session_id
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            iteration = _local_match_guard(cur, session_id, user_id)     # also refuses a frozen session
            state = _LocalMatchState(cur, session_id, iteration)

            # Answers of this round that no recluster has applied yet
            cur.execute("""
                SELECT COUNT(*) FILTER (WHERE COALESCE(source, 'user') NOT IN ('finalize', %s)),
                       COUNT(*) FILTER (WHERE source = %s)
                FROM cluster_feedback WHERE session_id = %s AND iteration = %s
            """, (LOCAL_MATCH_SOURCE, LOCAL_MATCH_SOURCE, session_id, iteration))
            pending, placed_this_round = cur.fetchone()
            if pending:
                raise HTTPException(
                    status_code=400,
                    detail=f"{pending} answer(s) of this round are not reclustered yet. Recluster first, then freeze."
                )
            linked = _linked_outliers(state)
            if placed_this_round and linked:
                raise HTTPException(
                    status_code=400,
                    detail=f"{len(linked)} outlier(s) are linked by earlier answers to an image now placed in a cluster. "
                           f"Recluster first, then freeze."
                )

            # Outliers by chain. A chain with a "no" between two of its own images contradicts itself
            split = {state.chain(a) for a, b, ok, _ in state.rows if not ok and state.chain(a) == state.chain(b)}
            chains, skipped = {}, 0
            for image_id in sorted(n for n, label in state.label_of.items() if label == -1):
                chain = state.chain(image_id)
                if chain in state._clustered or chain in split:
                    skipped += 1
                else:
                    chains.setdefault(chain, []).append(image_id)
            groups = sorted(chains.values(), key=lambda members: members[0])   # numbered by lowest image id
            counts = {
                "outliers": sum(len(members) for members in groups) + skipped,
                "identities": len(groups),
                "groups": sum(1 for members in groups if len(members) > 1),
                "skipped": skipped
            }
            if not request.confirm:
                return {"frozen": False, **counts}

            # Fresh numbers start above everything the session has stored, as in stabilise_labels
            cur.execute("SELECT COALESCE(MAX(cluster_label), -1) + 1 FROM cluster_assignments WHERE session_id = %s",
                        (session_id,))
            first_label = int(cur.fetchone()[0])

            features, id_to_idx = _local_match_features(cur, session_id)
            changed = 0
            for number, members in enumerate(groups, first_label):
                # Representative: the image closest to the others (the medoid rule); a single is its own
                medoid_id, similarity_of = members[0], {}
                if len(members) > 1 and features is not None and all(i in id_to_idx for i in members):
                    units = _unit_rows(features, [id_to_idx[i] for i in members])
                    cosine = units @ units.T
                    at = int(np.argmax(cosine.sum(axis=1)))
                    medoid_id = members[at]
                    similarity_of = {i: float((cosine[at, k] + 1) / 2) for k, i in enumerate(members)}
                for image_id in members:
                    is_medoid = image_id == medoid_id
                    cur.execute("""
                        UPDATE cluster_assignments SET cluster_label = %s, is_medoid = %s, similarity_to_medoid = %s
                        WHERE session_id = %s AND iteration = %s AND image_id = %s
                          AND NOT COALESCE(is_outlier_suggestion, FALSE) AND cluster_label = -1
                    """, (number, is_medoid, None if is_medoid else similarity_of.get(image_id),
                          session_id, iteration, image_id))
                    changed += cur.rowcount
            if changed != sum(len(members) for members in groups):
                conn.rollback()
                raise HTTPException(status_code=409,
                                    detail="The session changed meanwhile; reload the page and freeze again")
            cur.execute("""
                UPDATE reid_sessions SET frozen_at = NOW(), frozen_first_label = %s
                WHERE id = %s AND frozen_at IS NULL
            """, (first_label, session_id))
            if cur.rowcount != 1:
                conn.rollback()
                raise HTTPException(status_code=409, detail="The identities of this session are already frozen")
            conn.commit()
            logger.info(f"Freeze: session {session_id} frozen at iteration {iteration}: {counts['outliers']} outliers -> "
                        f"{counts['identities']} new identities ({counts['groups']} groups) from number {first_label}, "
                        f"{counts['skipped']} skipped")
            return {"frozen": True, "first_label": first_label, **counts}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Freezing identities failed: {e}", exc_info=True)
        conn.rollback()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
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
            
            # A cluster with a single image is left out, except the identities Freeze created
            # (numbered frozen_first_label or above)
            cur.execute("SELECT frozen_first_label FROM reid_sessions WHERE id = %s", (session_id,))
            frozen_first_label = cur.fetchone()[0]
            clusters = {k: v for k, v in clusters.items()
                        if len(v['images']) > 1 or (frozen_first_label is not None and k >= frozen_first_label)}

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


class _ZipStream:
    """Write-only target for zipfile that keeps nothing: what zipfile writes is collected until the
    caller takes it. It has tell() and no seek(), so zipfile treats it as a stream and records each
    file's size after the file's data instead of going back to its header."""

    def __init__(self):
        self._chunks = []
        self._position = 0

    def write(self, data):
        self._chunks.append(bytes(data))
        self._position += len(data)
        return len(data)

    def tell(self):
        return self._position

    def flush(self):
        pass

    def take(self):
        data = b"".join(self._chunks)
        self._chunks = []
        return data


@router.get("/download-clustering-images/{session_id}")
async def download_clustering_images(
    session_id: str,
    iteration: Optional[int] = None,
    user_id: int = Depends(get_current_user)
):
    """
    Download clustering results as ZIP with original images organized by cluster directories.

    Structure:
    - Tiger_<n>_<G>_<Left|Right>/ per finalised cluster: G the gender letter (M F L C U, omitted when unset),
      Left|Right the medoid's flank (omitted when it has none, e.g. non-tiger species); the same naming for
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
            dir_names = _cluster_dir_names(cur, session_id, iteration)   # Tiger_<n>_Left / _Right by medoid flank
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
            """Folder of a cluster inside the zip: Unknowns for outliers; Tiger_<n>_<G>_<Left|Right> at the root for a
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

        def generate_zip_stream():
            """The ZIP written to the response file by file, so only one photo is in memory at a time
            (generate_zip_simple above builds the whole archive in memory first). A photo is read in
            full before its entry is started, so one that cannot be read is skipped cleanly."""
            target = _ZipStream()
            with zipfile.ZipFile(target, 'w', zipfile.ZIP_STORED) as zf:
                zf.writestr("manifest.json", manifest_json)
                for archive_path, full_path, file_size in file_list:
                    try:
                        entry = zipfile.ZipInfo.from_file(full_path, archive_path)   # keeps the file's date, as zf.write does
                        with open(full_path, 'rb') as f:
                            data = f.read()
                    except Exception as e:
                        logger.error(f"Error adding {full_path} to ZIP: {e}")
                        continue
                    zf.writestr(entry, data)
                    yield target.take()
            yield target.take()     # the index zipfile writes when the archive is closed

        # Return streaming response
        # Note: Not setting Content-Length as ZIP size is hard to predict exactly
        # Browser will show bytes downloaded instead of percentage
        return StreamingResponse(
            generate_zip_stream(),
            # generate_zip_simple(),   # the in-memory version: uncomment this line and comment out the one above to go back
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
    Tiger_<cluster>_<G>_<Left|Right>_<file> (G the gender letter, Left|Right the medoid's flank, each omitted when absent;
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
            dir_names = _cluster_dir_names(cur, session_id, iteration)   # Tiger_<n>_Left / _Right by medoid flank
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