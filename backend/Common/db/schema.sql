-- Applied additively on startup by initialize_database.py: missing tables/indexes are created and
-- missing columns added with ALTER TABLE ... ADD COLUMN. Nothing is ever dropped.
-- Editing rules and what must be done by hand: see DB_ALTERATION_AND_MIGRATION_ASSUMPTIONS.md

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email VARCHAR(255) UNIQUE,
    username VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    is_guest BOOLEAN DEFAULT false,
    is_admin BOOLEAN DEFAULT false,
    reset_token VARCHAR(255),
    reset_token_expiry TIMESTAMP,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS classes (
    id INTEGER PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    species_code VARCHAR(10) -- TGR, LEO, ELE, etc.
);

CREATE EXTENSION IF NOT EXISTS vector;

-- ReID Schema

CREATE TABLE IF NOT EXISTS reid_sessions (
    id VARCHAR(255) PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    species_id INTEGER REFERENCES classes(id) NOT NULL,
    use_global_gallery BOOLEAN DEFAULT false,
    query_pre_cropped BOOLEAN DEFAULT false,
    gallery_pre_cropped BOOLEAN DEFAULT false,
    created_at TIMESTAMP DEFAULT NOW(),
    consent BOOLEAN DEFAULT false,
    processing_status VARCHAR(50) DEFAULT 'uploading', -- uploading, processing, completed, failed
    progress_percentage INTEGER DEFAULT 0,
    feature_model VARCHAR(50) DEFAULT 'megadescriptor', -- 'megadescriptor' or 'miewid'
    clustering_mode BOOLEAN DEFAULT false, -- true for clustering, false for query-gallery matching
    -- Freeze the Identities (POST /reid/freeze-identities). frozen_at: NULL = not frozen; a frozen session
    -- takes no answers, recluster, merge or Local ID Matching. frozen_first_label: the first cluster number
    -- Freeze handed out; clusters numbered at or above it are the new identities
    frozen_at TIMESTAMP,
    frozen_first_label INTEGER
);

-- Stores original uploaded images (query or gallery sets)
CREATE TABLE IF NOT EXISTS uploaded_images (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id),
    image_path VARCHAR(255) NOT NULL,
    image_type VARCHAR(10) NOT NULL, -- 'query' or 'gallery'
    user_id INTEGER REFERENCES users(id),
    species_id INTEGER REFERENCES classes(id),
    is_pre_cropped BOOLEAN DEFAULT false,
    is_global BOOLEAN DEFAULT false, -- for gallery images that become part of global gallery
    created_at TIMESTAMP DEFAULT NOW(),
    embedding VECTOR(1536), -- Store MegaDescriptor embeddings for clustering mode
    embedding_miewid VECTOR(2152) -- Store MiewID embeddings for clustering mode
);

-- Store individual animal crops from each uploaded image
CREATE TABLE IF NOT EXISTS animal_crops (
    id SERIAL PRIMARY KEY,
    uploaded_image_id INTEGER REFERENCES uploaded_images(id),
    crop_coordinates JSONB NOT NULL, -- {x, y, width, height, confidence}
    animal_sequence INTEGER NOT NULL, -- 1st, 2nd, 3rd animal in the image
    animal_id VARCHAR(255),
    detection_confidence FLOAT, -- MegaDetector confidence
    cropped_image_path VARCHAR(255), -- Path to saved crop file
    flank VARCHAR(10), -- 'left' | 'right' | NULL when not classified (non-tiger species)
    -- Flank classifier softmax confidence for the predicted class
    flank_confidence FLOAT,
    created_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(uploaded_image_id, animal_sequence)
);

-- Clustering-specific tables for HITL iterative refinement

-- Store cluster assignments per iteration
CREATE TABLE IF NOT EXISTS cluster_assignments (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id) ON DELETE CASCADE,
    iteration INTEGER NOT NULL DEFAULT 0,
    image_id INTEGER REFERENCES uploaded_images(id) ON DELETE CASCADE,
    cluster_label INTEGER NOT NULL,  -- -1 for outliers
    is_medoid BOOLEAN DEFAULT FALSE,
    similarity_to_medoid FLOAT DEFAULT NULL,  -- Cosine similarity to cluster medoid (NULL for outliers/medoids)
    is_outlier_suggestion BOOLEAN DEFAULT FALSE,  -- TRUE for suggested outliers appended to clusters
    suggested_for_cluster INTEGER DEFAULT NULL,  -- Which cluster this outlier is suggested for (NULL if not a suggestion)
    created_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(session_id, iteration, image_id, suggested_for_cluster)  -- Allow same outlier suggested for multiple clusters
);

-- Store user feedback for clustering (replaces user_feedback for clustering mode)
CREATE TABLE IF NOT EXISTS cluster_feedback (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id) ON DELETE CASCADE,
    iteration INTEGER NOT NULL,
    image_id INTEGER REFERENCES uploaded_images(id),
    medoid_id INTEGER REFERENCES uploaded_images(id),
    is_correct BOOLEAN NOT NULL,  -- True = ML pair, False = CL pair
    -- 'user' = clicked on the page; 'finalize' = written by POST /finalize-cluster for every member of
    -- a finalised cluster (deleted again when the cluster is un-finalised); 'merge' = medoid-to-medoid
    -- must-links of POST /merge-clusters; 'local_match' = must-link of a Local ID Matching select
    source VARCHAR(20) DEFAULT 'user',
    created_at TIMESTAMP DEFAULT NOW()
);

-- User-chosen visual representative per cluster number. Display only: feedback, suggestions and
-- refinement keep using the computed medoid. Shown only while the image is a member of that
-- cluster and must-link-connected to its current medoid; evaluated on every read, never purged.
CREATE TABLE IF NOT EXISTS cluster_representatives (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id) ON DELETE CASCADE,
    cluster_label INTEGER NOT NULL,
    image_id INTEGER REFERENCES uploaded_images(id) ON DELETE CASCADE,
    created_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(session_id, cluster_label)
);

-- One row per finalised cluster number of a session. The tick locks every current member of the
-- cluster (their must-links to the medoid are derived on read, never stored); the cross deletes the
-- row. gender: one of the values in CLUSTER_GENDERS (reid.py), NULL when not set.
CREATE TABLE IF NOT EXISTS finalized_clusters (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id) ON DELETE CASCADE,
    cluster_label INTEGER NOT NULL,
    gender VARCHAR(20),
    created_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(session_id, cluster_label)
);

-- Local ID Matching: outliers the user rejected for a finalised cluster number. Only a hide list for
-- that cluster's row on the matching page. Not a constraint: reclustering, merging and the matching
-- checks never read it.
CREATE TABLE IF NOT EXISTS local_match_rejections (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id) ON DELETE CASCADE,
    cluster_label INTEGER NOT NULL,
    image_id INTEGER REFERENCES uploaded_images(id) ON DELETE CASCADE,
    created_at TIMESTAMP DEFAULT NOW(),
    UNIQUE(session_id, cluster_label, image_id)
);

-- Store distance matrices (metadata only, actual matrix saved as numpy file)
CREATE TABLE IF NOT EXISTS distance_matrices (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255) REFERENCES reid_sessions(id) ON DELETE CASCADE,
    file_path VARCHAR(500) NOT NULL,  -- Path to .npy file
    matrix_shape VARCHAR(50),  -- e.g., "(500, 500)"
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_reid_sessions_user_id ON reid_sessions(user_id);
CREATE INDEX IF NOT EXISTS ix_reid_sessions_user_species ON reid_sessions(user_id, species_id);
CREATE INDEX IF NOT EXISTS ix_uploaded_images_session_type ON uploaded_images(session_id, image_type);
CREATE INDEX IF NOT EXISTS ix_animal_crops_uploaded_image ON animal_crops(uploaded_image_id);

-- Clustering indexes
CREATE INDEX IF NOT EXISTS idx_cluster_assignments_session_iter ON cluster_assignments(session_id, iteration);
CREATE INDEX IF NOT EXISTS idx_cluster_assignments_cluster ON cluster_assignments(session_id, iteration, cluster_label);
CREATE INDEX IF NOT EXISTS idx_cluster_feedback_session_iter ON cluster_feedback(session_id, iteration);
CREATE INDEX IF NOT EXISTS idx_cluster_assignments_similarity ON cluster_assignments(session_id, iteration, cluster_label, similarity_to_medoid DESC NULLS LAST);