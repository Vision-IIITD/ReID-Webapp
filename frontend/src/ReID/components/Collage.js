import React, { useState, useEffect, useCallback } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import './Collage.css';
import Header from "../../Common/Header.js";

const Collage = () => {
  const location = useLocation();
  const navigate = useNavigate();
  const [matchResults, setMatchResults] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const [processing, setProcessing] = useState(true);
  const [processingStatus, setProcessingStatus] = useState('uploading');
  const [progressPercentage, setProgressPercentage] = useState(0);
  const [pollingCount, setPollingCount] = useState(0);
  
  const sessionId = location.state?.sessionId;
  const API_BASE_URL = process.env.REACT_APP_API_BASE_URL; 
  
  const [showDialog, setShowDialog] = useState(false);
  const [selectedMatch, setSelectedMatch] = useState(null);
  const [dialogFeedbackSubmitted, setDialogFeedbackSubmitted] = useState(false);
  
  const [feedbackHistory, setFeedbackHistory] = useState({});
  const [isChangingFeedback, setIsChangingFeedback] = useState(false);

  // Clustering mode state
  const [clusteringMode, setClusteringMode] = useState(false);
  const [clusterResults, setClusterResults] = useState([]);
  const [currentIteration, setCurrentIteration] = useState(0);
  const [clusterFeedback, setClusterFeedback] = useState({});  // {imageId: {medoidId, isCorrect}}
  const [clusterSummary, setClusterSummary] = useState(null);  // Summary stats from API

  // Pagination state - per cluster pagination for large clusters
  const [clusterImagePage, setClusterImagePage] = useState({});  // {clusterId: currentPage}
  const imagesPerClusterPage = 45;  // 5 rows × 9 images = 45 images per page

  // Download state
  const [isDownloadingImages, setIsDownloadingImages] = useState(false);

  // Merge clusters state
  const [mergeMode, setMergeMode] = useState(false);
  const [sourceCluster, setSourceCluster] = useState(null);
  const [allClusterSimilarities, setAllClusterSimilarities] = useState({}); // Pre-computed similarities
  const [mergeTopK, setMergeTopK] = useState(10);
  const [mergeSelectedTarget, setMergeSelectedTarget] = useState(null);
  const [isLoadingSimilarities, setIsLoadingSimilarities] = useState(false);

  useEffect(() => {
    // Redirect if no session ID
    if (!sessionId) {
      navigate('/re-identification-landing-page');
      return;
    }
  }, [sessionId, navigate]);

  const fetchResults = useCallback(async () => {
    try {
      console.log(`Fetching results for session: ${sessionId} (attempt ${pollingCount + 1})`);
      const response = await fetch(`${API_BASE_URL}/reid/results/${sessionId}`, {
        credentials: 'include'
      });
      
      if (!response.ok) {
        throw new Error(`Failed to fetch results: ${response.status} ${response.statusText}`);
      }
      
      const data = await response.json();
      console.log("Fetched results:", data);

      // Update processing status and progress
      setProcessingStatus(data.processing_status);
      setProgressPercentage(data.progress_percentage || 0);

      // Detect mode from response
      if (data.clustering_mode || data.clusters) {
        setClusteringMode(true);
        console.log(`Setting cluster results - Iteration: ${data.iteration}, Clusters: ${data.clusters?.length || 0}`);
        console.log("Cluster data:", data.clusters);

        // Only update cluster results if processing is complete OR if we have actual clusters
        // This prevents showing "No clustering results found" during processing
        if (data.processing_status === 'completed' || (data.clusters && data.clusters.length > 0)) {
          setClusterResults(data.clusters || []);
          setCurrentIteration(data.iteration || 0);
          setClusterSummary(data.summary || null);  // Store summary stats

          // Initialize pagination for each cluster (page 1 by default)
          if (data.clusters) {
            const initialPages = {};
            data.clusters.forEach(cluster => {
              initialPages[cluster.cluster_id] = 1;
              console.log(`  Cluster ${cluster.cluster_id}: ${cluster.images?.length || 0} images`);
            });
            setClusterImagePage(initialPages);
          }
        } else {
          console.log("Processing still ongoing, keeping previous cluster results");
        }
      }

      // Check if processing is complete
      if (data.processing_status === 'completed') {
        console.log("Processing complete, rendering results");

        if (!data.clustering_mode && !data.clusters) {
          // Matching mode
          setMatchResults(data.results || []);
        }

        setProcessing(false);

        // Fetch feedback data once processing is complete
        try {
          const feedbackEndpoint = (data.clustering_mode || data.clusters)
            ? `${API_BASE_URL}/reid/cluster-feedback?session_id=${sessionId}`
            : `${API_BASE_URL}/reid/feedback?session_id=${sessionId}`;

          const feedbackResponse = await fetch(feedbackEndpoint, {
            credentials: 'include'
          });
          if (feedbackResponse.ok) {
            const feedbackData = await feedbackResponse.json();
            console.log("Fetched feedback data:", feedbackData);

            if (data.clustering_mode || data.clusters) {
              // Clustering feedback - feedbackData has {feedback: [...]} structure
              const feedbackMap = {};
              const feedbackArray = feedbackData.feedback || feedbackData;
              if (Array.isArray(feedbackArray)) {
                feedbackArray.forEach(item => {
                  feedbackMap[item.image_id] = {
                    medoidId: item.medoid_id,
                    isCorrect: item.is_correct
                  };
                });
              }
              setClusterFeedback(feedbackMap);
              console.log("Loaded cluster feedback:", feedbackMap);
            } else {
              // Matching feedback
              const feedbackMap = {};
              const feedbackArray = Array.isArray(feedbackData) ? feedbackData : [];
              feedbackArray.forEach(item => {
                const key = `${item.query_image_id}:${item.gallery_image_id}`;
                feedbackMap[key] = {
                  id: item.id,
                  isCorrect: item.is_correct
                };
              });
              setFeedbackHistory(feedbackMap);
            }
          }
        } catch (err) {
          console.warn("Could not fetch feedback history:", err);
        }
      } else if (data.processing_status === 'failed') {
        setProcessing(false);
        setError("Processing failed. Please try again or contact support.");
      } else {
        // Still processing - continue polling
        console.log(`Status: ${data.processing_status}, Progress: ${data.progress_percentage}%`);
        
        // Store partial results if available
        if (data.results && data.results.length > 0) {
          setMatchResults(data.results);
        }
        
        // Continue polling if we haven't reached the limit
        if (pollingCount < 15000) { // Limit to 150 attempts (25 minutes with 10s interval)
          setPollingCount(prev => prev + 1);
        } else {
          // Stop polling after limit reached
          setProcessing(false);
          setError("Processing is taking longer than expected. Please check back later or contact support.");
        }
      }
    } catch (error) {
      console.error("Error fetching results:", error);
      setError(`Error: ${error.message}`);
      setProcessing(false);
    } finally {
      setIsLoading(false);
    }
  }, [sessionId, API_BASE_URL, pollingCount]);

  useEffect(() => {
    if (!sessionId) {
      return;
    }

    // Only do initial fetch if not already processing
    // If processing=true, it means we just triggered refinement and polling will handle updates
    if (!processing) {
      fetchResults();
    }

    // Set up polling if still processing
    let pollingInterval;
    if (processing && processingStatus !== 'completed' && processingStatus !== 'failed') {
      pollingInterval = setInterval(() => {
        fetchResults();
      }, 2000); // Poll every 10 seconds
    }

    return () => {
      if (pollingInterval) {
        clearInterval(pollingInterval);
      }
    };
  }, [sessionId, fetchResults, processing, processingStatus]);

  const handleBackToUpload = () => {
    navigate('/re-identification-landing-page');
  };

  const handleDownloadResults = async () => {
    try {
      const endpoint = clusteringMode
        ? `${API_BASE_URL}/reid/download-clustering-results/${sessionId}?iteration=${currentIteration}`
        : `${API_BASE_URL}/reid/download/${sessionId}`;

      const res = await fetch(endpoint, {
        method: 'GET',
        credentials: 'include'
      });
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = clusteringMode
        ? `clustering_results_${sessionId}_iter${currentIteration}.json`
        : `reid_results_${sessionId}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (error) {
      console.error("Error downloading results:", error);
      alert("Failed to download results. Please try again.");
    }
  };

  const handleDownloadImages = async () => {
    try {
      setIsDownloadingImages(true);

      const endpoint = `${API_BASE_URL}/reid/download-clustering-images/${sessionId}?iteration=${currentIteration}`;

      const res = await fetch(endpoint, {
        method: 'GET',
        credentials: 'include'
      });

      if (!res.ok) {
        const errorText = await res.text();
        throw new Error(`Download failed: ${res.status} - ${errorText}`);
      }

      // Get total images count from header if available
      const totalImages = res.headers.get('X-Total-Images');
      const totalClusters = res.headers.get('X-Total-Clusters');
      console.log(`Downloading ${totalImages} images from ${totalClusters} clusters`);

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `clustering_results_${sessionId}_iter${currentIteration}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);

    } catch (error) {
      console.error("Error downloading images:", error);
      alert(`Failed to download images: ${error.message}`);
    } finally {
      setIsDownloadingImages(false);
    }
  };

  const handleQuickFeedback = async (queryImageId, galleryImageId, isCorrect) => {
    try {
      const response = await fetch(`${API_BASE_URL}/reid/feedback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        credentials: 'include',
        body: JSON.stringify({
          session_id: sessionId,
          query_image_id: queryImageId,
          gallery_image_id: galleryImageId,
          is_correct: isCorrect
        }),
      });

      if (!response.ok) {
        throw new Error('Failed to submit feedback');
      }

      const data = await response.json();
      const feedbackKey = `${queryImageId}:${galleryImageId}`;

      // Update feedback history state
      setFeedbackHistory(prev => ({
        ...prev,
        [feedbackKey]: {
          id: data.id,
          isCorrect: isCorrect
        }
      }));

      console.log(`Feedback submitted: ${isCorrect ? 'Correct' : 'Incorrect'} match`);
    } catch (error) {
      console.error("Error submitting quick feedback:", error);
      alert(`Error submitting feedback: ${error.message}`);
    }
  };

  // Clustering mode handlers
  const handleClusterFeedback = (imageId, medoidId, isCorrect) => {
    setClusterFeedback(prev => ({
      ...prev,
      [imageId]: { medoidId, isCorrect }
    }));
  };

  const handleRecluster = async () => {
    if (Object.keys(clusterFeedback).length === 0) {
      alert("Please provide some feedback first by marking images as correct (✓) or incorrect (✗)");
      return;
    }

    try {
      setProcessing(true);
      setProcessingStatus('processing');
      setClusterResults([]);  // Clear old results immediately to show processing screen

      const feedbackArray = Object.entries(clusterFeedback).map(([imageId, data]) => ({
        image_id: parseInt(imageId),
        medoid_id: data.medoidId,
        is_correct: data.isCorrect
      }));

      const response = await fetch(`${API_BASE_URL}/reid/refine-clustering`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({
          session_id: sessionId,
          feedback: feedbackArray
        })
      });

      if (!response.ok) {
        throw new Error('Failed to refine clustering');
      }

      const result = await response.json();
      console.log('Refinement started:', result);

      // Clear feedback and refresh results
      setClusterFeedback({});

      // Start polling for updated results
      // Wait 2 seconds before first fetch to avoid race condition, but don't wait full 10s
      setPollingCount(0);
      setTimeout(() => {
        fetchResults();
      }, 500);
    } catch (error) {
      console.error("Error refining clustering:", error);
      alert(`Error: ${error.message}`);
      setProcessing(false);
    }
  };

  // Merge clusters handlers
  const handleMergeMode = async () => {
    if (!mergeMode) {
      // Entering merge mode - fetch all similarities
      try {
        setIsLoadingSimilarities(true);
        const response = await fetch(
          `${API_BASE_URL}/reid/all-cluster-similarities/${sessionId}?top_k=${mergeTopK}`,
          {
            credentials: 'include'
          }
        );

        if (!response.ok) {
          throw new Error('Failed to fetch cluster similarities');
        }

        const data = await response.json();
        setAllClusterSimilarities(data.cluster_similarities);
        setMergeMode(true);

        console.log('Pre-computed similarities for', Object.keys(data.cluster_similarities).length, 'clusters');
      } catch (error) {
        console.error('Error fetching similarities:', error);
        alert('Failed to enter merge mode: ' + error.message);
      } finally {
        setIsLoadingSimilarities(false);
      }
    } else {
      // Exiting merge mode - clear state
      setMergeMode(false);
      setSourceCluster(null);
      setAllClusterSimilarities({});
      setMergeSelectedTarget(null);
    }
  };

  const handleCancelMerge = () => {
    setMergeMode(false);
    setSourceCluster(null);
    setAllClusterSimilarities({});
    setMergeSelectedTarget(null);
  };

  const handleSelectSourceCluster = (cluster) => {
    setSourceCluster(cluster);
    setMergeSelectedTarget(null); // Clear any previous selection
  };

  const handleSelectTargetRepresentative = (representative) => {
    if (mergeSelectedTarget?.image_id === representative.image_id) {
      // Undo selection
      setMergeSelectedTarget(null);
    } else {
      // Select target
      setMergeSelectedTarget(representative);
    }
  };

  const handleConfirmMerge = async () => {
    if (!sourceCluster || !mergeSelectedTarget) return;

    const confirmed = window.confirm(
      `Merge Cluster ${sourceCluster.cluster_id} with Cluster ${mergeSelectedTarget.cluster_id}?`
    );

    if (!confirmed) return;

    try {
      const response = await fetch(`${API_BASE_URL}/reid/merge-clusters`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({
          session_id: sessionId,
          cluster_id_1: sourceCluster.cluster_id,
          cluster_id_2: mergeSelectedTarget.cluster_id,
          iteration: currentIteration
        })
      });

      const result = await response.json();

      if (result.success) {
        alert(result.message);

        // Load existing feedback from server to update annotation count
        try {
          const feedbackResponse = await fetch(`${API_BASE_URL}/reid/cluster-feedback?session_id=${sessionId}`, {
            credentials: 'include'
          });
          if (feedbackResponse.ok) {
            const feedbackData = await feedbackResponse.json();
            const feedbackMap = {};
            feedbackData.feedback.forEach(f => {
              feedbackMap[f.image_id] = { medoidId: f.medoid_id, isCorrect: f.is_correct };
            });
            setClusterFeedback(feedbackMap);
            console.log('Loaded feedback after merge:', Object.keys(feedbackMap).length, 'annotations');
          }
        } catch (error) {
          console.error('Error loading feedback:', error);
        }

        // Exit merge mode and return to normal clustering view
        setMergeMode(false);
        setSourceCluster(null);
        setAllClusterSimilarities({});
        setMergeSelectedTarget(null);
      } else {
        alert(`Merge failed: ${result.message}`);
      }
    } catch (error) {
      console.error("Error merging clusters:", error);
      alert(`Error: ${error.message}`);
    }
  };

  const handleChangeTopK = async (newTopK) => {
    setMergeTopK(newTopK);
    // Re-fetch with new top_k
    try {
      setIsLoadingSimilarities(true);
      const response = await fetch(
        `${API_BASE_URL}/reid/all-cluster-similarities/${sessionId}?top_k=${newTopK}`,
        {
          credentials: 'include'
        }
      );
      const data = await response.json();
      setAllClusterSimilarities(data.cluster_similarities);
    } catch (error) {
      console.error('Error updating top-k:', error);
      alert('Failed to update filter: ' + error.message);
    } finally {
      setIsLoadingSimilarities(false);
    }
  };

  // Pagination helpers for clusters
  const handleClusterPageChange = (clusterId, newPage) => {
    setClusterImagePage(prev => ({
      ...prev,
      [clusterId]: newPage
    }));
  };

  const getPaginatedClusterImages = (cluster) => {
    const currentPage = clusterImagePage[cluster.cluster_id] || 1;
    const startIdx = (currentPage - 1) * imagesPerClusterPage;
    const endIdx = startIdx + imagesPerClusterPage;

    // Filter out medoid from regular images
    const nonMedoidImages = cluster.images.filter(
      img => img.image_id !== cluster.medoid_image_id
    );

    return {
      images: nonMedoidImages.slice(startIdx, endIdx),
      totalPages: Math.ceil(nonMedoidImages.length / imagesPerClusterPage),
      currentPage: currentPage,
      totalImages: nonMedoidImages.length
    };
  };

  const handleClusterImageClick = (cluster, image, medoidImage) => {
    console.log("cluster image clicked", image);

    setSelectedMatch({
      queryResult: {
        query_image: medoidImage.image_path,
        query_image_id: medoidImage.image_id,
      },
      match:{
        image_path: image.image_path,
        gallery_image_id: image.image_id,
        id: image.image_id,
        score: image.similarity_to_medoid || null,
        is_outlier_suggestion: image.is_outlier_suggestion || false,
      },
      clusterMode: true,
      clusterId: cluster.cluster_id,
      medoidId: cluster.medoid_image_id,
      iteration: currentIteration
    });

    const existingFeedback = clusterFeedback[image.image_id];
    setDialogFeedbackSubmitted(!!existingFeedback);
    setIsChangingFeedback(false);

    setShowDialog(true)

  };

  const getImageUrl = (imagePath, imageSessionId = null) => {
    if (!imagePath) {
      console.warn("Invalid image path:", imagePath);
      return null;
    }
    
    if (imagePath.includes('__MACOSX') || imagePath.includes('._') || imagePath.includes('.DS_Store')) {
      console.warn("Skipping macOS metadata file:", imagePath);
      return null;
    }
    
    if (imagePath.startsWith('http://') || imagePath.startsWith('https://')) {
      return imagePath;
    }
    
    // Make sure we're using encodeURIComponent for the path
    const encodedPath = encodeURIComponent(imagePath);
    
    // Use the dedicated image endpoint with appropriate session ID
    const actualSessionId = imageSessionId || sessionId;
    const url = `${API_BASE_URL}/reid/images/${actualSessionId}/${encodedPath}`;
    console.log("Trying to access image URL:", url);
    
    return url;
  };

  const handleImageError = (e) => {
    console.error('Image failed to load:', e.target.src);
    e.target.src = 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cmVjdCB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgZmlsbD0iI2VlZWVlZSIvPjx0ZXh0IHg9IjUwJSIgeT0iNTAlIiBmb250LWZhbWlseT0iQXJpYWwsIHNhbnMtc2VyaWYiIGZvbnQtc2l6ZT0iMjAiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGFsaWdubWVudC1iYXNlbGluZT0ibWlkZGxlIiBmaWxsPSIjOTk5OTk5Ij5JbWFnZSBOb3QgRm91bmQ8L3RleHQ+PC9zdmc+';
    e.target.onerror = null; 
  };

  const getFeedbackForPair = (queryImageId, galleryImageId) => {
    const key = `${queryImageId}:${galleryImageId}`;
    return feedbackHistory[key];
  };

  const handleGalleryImageClick = (queryResult, match) => {
    console.log("Gallery image clicked:", match);
    
    setSelectedMatch({
      queryResult: queryResult,
      match: match
    });
    
    // Check if feedback already exists for this pair
    const existingFeedback = getFeedbackForPair(queryResult.query_image_id, match.gallery_image_id);
    setDialogFeedbackSubmitted(!!existingFeedback);
    setIsChangingFeedback(false);
    
    setShowDialog(true);
  };

  const handleFeedback = async (isCorrect) => {
    try {
      if (!selectedMatch || !selectedMatch.queryResult || !selectedMatch.match) {
        throw new Error('Missing required match information');
      }

      // Handle clustering mode feedback
      if (selectedMatch.clusterMode) {
        handleClusterFeedback(
          selectedMatch.match.gallery_image_id,
          selectedMatch.medoidId,
          isCorrect
        );
        setDialogFeedbackSubmitted(true);
        setIsChangingFeedback(false);
        return;
      }

      // Handle matching mode feedback
      const response = await fetch(`${API_BASE_URL}/reid/feedback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        credentials: 'include',
        body: JSON.stringify({
          session_id: sessionId,
          query_image_id: selectedMatch.queryResult.query_image_id,
          gallery_image_id: selectedMatch.match.gallery_image_id,
          is_correct: isCorrect
        }),
      });

      if (!response.ok) {
        throw new Error('Failed to submit feedback');
      }
      
      const data = await response.json();
      const feedbackKey = `${selectedMatch.queryResult.query_image_id}:${selectedMatch.match.gallery_image_id}`;
      
      // Update feedback history state
      setFeedbackHistory(prev => ({
        ...prev,
        [feedbackKey]: {
          id: data.id,
          isCorrect: isCorrect
        }
      }));
      
      setDialogFeedbackSubmitted(true);
      setIsChangingFeedback(false);
    } catch (error) {
      console.error("Error submitting feedback:", error);
      alert(`Error submitting feedback: ${error.message}`);
    }
  };

  const getProcessingMessage = () => {
    switch (processingStatus) {
      case 'uploading':
        return 'Uploading and extracting images...';
      case 'processing':
        return 'Processing images and extracting features...';
      default:
        return 'Processing images...';
    }
  };

  if (isLoading && pollingCount === 0) {
    return (
      <div className="collage-container">
        <Header activeLink="home" showNotification={false} />
        <div className="loading-indicator">
          <div className="spinner"></div>
          <p>Loading session...</p>
        </div>
      </div>
    );
  }

  if (processing) {
    return (
      <div className="collage-container">
        <Header activeLink="home" showNotification={false} />
        <div className="loading-indicator">
          <div className="spinner"></div>
          <p>{getProcessingMessage()}</p>
          <div className="progress-container">
            <div className="progress-bar">
              <div 
                className="progress-fill"
                style={{ width: `${progressPercentage}%` }}
              ></div>
            </div>
            <div className="progress-text">{progressPercentage}% Complete</div>
          </div>
          <p className="processing-details">
            {matchResults.length > 0 ? 
              `Partial results available. Processing ${processingStatus}...` :
              'This may take several minutes depending on the number of images.'}
          </p>
          <button className="back-button" onClick={handleBackToUpload}>
            Back to Upload
          </button>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="collage-container">
        <Header activeLink="home" showNotification={false} />
        <div className="error-display">
          <h2>Something went wrong</h2>
          <p>{error}</p>
          <button onClick={handleBackToUpload}>Back to Upload</button>
        </div>
      </div>
    );
  }

  return (
    <div className="collage-container">
      <Header activeLink="home" showNotification={false} />
      <div className="collage-header">
        <div className="header-content">
          <h1>{clusteringMode ? `Clustering Results - Iteration ${currentIteration}` : 'Re-Identification Results'}</h1>
          {clusteringMode && clusterSummary && (
            <div className="clustering-summary">
              <span className="stat-item">
                <strong>Clusters:</strong> {clusterSummary.total_clusters}
              </span>
              <span className="stat-separator">|</span>
              <span className="stat-item">
                <strong>Total Images:</strong> {clusterSummary.total_images}
              </span>
              <span className="stat-separator">|</span>
              <span className="stat-item">
                <strong>Outliers:</strong> {clusterSummary.total_outliers}
              </span>
            </div>
          )}
        </div>
        <div className="action-buttons">
          {clusteringMode && !mergeMode && (
            <button
              className="merge-clusters-button"
              onClick={handleMergeMode}
              title="Merge two clusters into one"
            >
              Merge Clusters
            </button>
          )}
          {clusteringMode && mergeMode && (
            <button
              className="cancel-merge-button"
              onClick={handleCancelMerge}
              title="Cancel merge operation"
            >
              Cancel Merge
            </button>
          )}
          {clusteringMode && !mergeMode && (
            <button
              className="download-images-button"
              onClick={handleDownloadImages}
              disabled={isDownloadingImages}
              title="Download all images organized by cluster folders"
            >
              {isDownloadingImages ? (
                <>
                  <span className="button-spinner"></span>
                  Preparing Download...
                </>
              ) : (
                'Download Images (ZIP)'
              )}
            </button>
          )}
          <button
            className="download-results-button"
            onClick={handleDownloadResults}
          >
            {clusteringMode ? 'Download Metadata (JSON)' : 'Download Results'}
          </button>
          <button className="back-button" onClick={handleBackToUpload}>
            Back to Upload
          </button>
        </div>
      </div>

      {clusteringMode ? (
        /* Clustering mode display */
        clusterResults.length === 0 ? (
          <div className="no-results">
            <p>No clustering results found.</p>
          </div>
        ) : mergeMode ? (
          /* Merge mode UI - EXACTLY like clustering mode layout */
          isLoadingSimilarities ? (
            /* Loading indicator */
            <div className="merge-loading-container">
              <div className="merge-loading-spinner"></div>
              <p>Computing similarities between clusters...</p>
              <p className="loading-details">This may take a few moments for large numbers of clusters</p>
            </div>
          ) : (
            /* Normal clustering layout but showing similar representatives instead of member images */
            <div className="clustering-content">
              {clusterResults.map((cluster) => {
                const medoidImage = cluster.images.find(img => img.image_id === cluster.medoid_image_id);
                const similarClusters = allClusterSimilarities[cluster.cluster_id] || [];

                return (
                  <div key={`merge-cluster-${cluster.cluster_id}`} className="cluster-card">
                    <div className="cluster-header">
                      <h2>Cluster {cluster.cluster_id}</h2>
                      <span className="cluster-count">
                        ({similarClusters.length} similar clusters)
                      </span>
                    </div>

                    <div className="cluster-images-grid">
                      {/* Display similar representatives in rows of 10 (medoid + 9 representatives) */}
                      {Array.from({ length: Math.ceil(similarClusters.length / 9) || 1 }).map((_, rowIndex) => {
                        const startIdx = rowIndex * 9;
                        const rowRepresentatives = similarClusters.slice(startIdx, startIdx + 9);

                        return (
                          <div key={`row-${rowIndex}`} className="cluster-row">
                            {/* Medoid in leftmost column */}
                            {rowIndex === 0 ? (
                              <div className="medoid-cell">
                                {medoidImage && (
                                  <>
                                    <img
                                      src={getImageUrl(medoidImage.image_path)}
                                      alt="Medoid"
                                      className="medoid-image"
                                      onError={handleImageError}
                                    />
                                    <div className="image-label">Representative</div>
                                  </>
                                )}
                              </div>
                            ) : (
                              <div className="medoid-cell medoid-placeholder">
                                <div className="medoid-continuation">↑</div>
                              </div>
                            )}

                            {/* Similar cluster representatives */}
                            {rowRepresentatives.map((rep) => {
                              const isSelected = mergeSelectedTarget?.image_id === rep.image_id;

                              return (
                                <div key={rep.image_id} className="cluster-image-cell">
                                  {/* Feedback buttons - only allow one selection */}
                                  <div
                                    className={`quick-feedback-btn-corner correct ${isSelected ? 'selected' : ''}`}
                                    title={`Select Cluster ${rep.cluster_id} to merge (similarity: ${rep.similarity.toFixed(2)})`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setSourceCluster(cluster);
                                      handleSelectTargetRepresentative(rep);
                                    }}
                                  >
                                    ✓
                                  </div>

                                  <img
                                    src={getImageUrl(rep.image_path)}
                                    alt={`Cluster ${rep.cluster_id} Representative`}
                                    className={`cluster-image ${isSelected ? 'correct-match' : ''}`}
                                    onError={handleImageError}
                                    onClick={() => {
                                      // Make representative clickable like normal cluster images
                                      // Create a representative object that matches the image structure
                                      const repAsImage = {
                                        image_id: rep.image_id,
                                        image_path: rep.image_path,
                                        similarity_to_medoid: rep.similarity,
                                        is_outlier_suggestion: false
                                      };
                                      handleClusterImageClick(cluster, repAsImage, medoidImage);
                                    }}
                                    style={{ cursor: 'pointer' }}
                                    title="Click to compare representatives"
                                  />

                                  <div className="similarity-badge">
                                    <span className="cluster-label">Cluster {rep.cluster_id}</span>
                                    <span className="similarity-value">{rep.similarity.toFixed(2)}</span>
                                  </div>
                                </div>
                              );
                            })}

                            {/* Empty cells to maintain grid structure */}
                            {Array.from({ length: 9 - rowRepresentatives.length }).map((_, idx) => (
                              <div key={`empty-${idx}`} className="cluster-image-cell empty"></div>
                            ))}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}

              {/* Confirm merge button */}
              {mergeSelectedTarget && (
                <button
                  className="recluster-button confirm-merge-button"
                  onClick={handleConfirmMerge}
                >
                  Re-cluster with Feedback (Merge Cluster {sourceCluster.cluster_id} with Cluster {mergeSelectedTarget.cluster_id})
                </button>
              )}
            </div>
          )
        ) : (
          /* Normal clustering display */
          <div className="clustering-content">
            {clusterResults.map((cluster) => {
              const { images: paginatedImages, totalPages, currentPage, totalImages } = getPaginatedClusterImages(cluster);
              const medoidImage = cluster.images.find(img => img.image_id === cluster.medoid_image_id);

              return (
                <div key={`cluster-${cluster.cluster_id}`} className="cluster-card">
                  <div className="cluster-header">
                    <h2>Cluster {cluster.cluster_id}</h2>
                    <span className="cluster-count">({totalImages + 1} images total)</span>
                  </div>

                  <div className="cluster-images-grid">
                    {/* Display images in rows of 10 (medoid + 9 images) */}
                    {Array.from({ length: Math.ceil(paginatedImages.length / 9) }).map((_, rowIndex) => {
                      const startIdx = rowIndex * 9;
                      const rowImages = paginatedImages.slice(startIdx, startIdx + 9);

                      return (
                        <div key={`row-${rowIndex}`} className="cluster-row">
                          {/* Medoid in leftmost column */}
                          {rowIndex === 0 ? (
                            <div className="medoid-cell">
                              {medoidImage && (
                                <>
                                  <img
                                    src={getImageUrl(medoidImage.image_path)}
                                    alt="Medoid"
                                    className="medoid-image"
                                    onError={handleImageError}
                                  />
                                  <div className="image-label">Representative</div>
                                </>
                              )}
                            </div>
                          ) : (
                            <div className="medoid-cell medoid-placeholder">
                              <div className="medoid-continuation">↑</div>
                            </div>
                          )}

                          {/* Remaining images in this row */}
                          {rowImages.map((image) => {
                            const feedback = clusterFeedback[image.image_id];
                            const isOutlier = image.is_outlier_suggestion;

                            // Only apply feedback highlighting if it's for THIS cluster's representative
                            const isRelevantFeedback = feedback && feedback.medoidId === cluster.medoid_image_id;

                            return (
                              <div key={image.image_id} className={`cluster-image-cell ${isOutlier ? 'outlier-cell' : ''}`}>
                                {/* Outlier badge */}
                                {isOutlier && <span className="outlier-badge">Suggested</span>}

                                {/* Feedback buttons */}
                                <div
                                  className={`quick-feedback-btn-corner correct ${isRelevantFeedback && feedback.isCorrect ? 'selected' : ''}`}
                                  title={isOutlier
                                    ? "Merge this outlier into the cluster"
                                    : "Mark as correct (same individual as representative)"}
                                  onClick={() => handleClusterFeedback(image.image_id, cluster.medoid_image_id, true)}
                                >
                                  ✓
                                </div>
                                <div
                                  className={`quick-feedback-btn-corner incorrect ${isRelevantFeedback && !feedback.isCorrect ? 'selected' : ''}`}
                                  title={isOutlier
                                    ? "Reject this outlier from the cluster"
                                    : "Mark as incorrect (different individual)"}
                                  onClick={() => handleClusterFeedback(image.image_id, cluster.medoid_image_id, false)}
                                >
                                  ✗
                                </div>

                                <img
                                  src={getImageUrl(image.image_path)}
                                  alt={`Image ${image.image_id}`}
                                  className={`cluster-image
                                    ${isOutlier ? 'outlier-suggestion' : ''}
                                    ${isRelevantFeedback ? (feedback.isCorrect ? 'correct-match' : 'incorrect-match') : ''}`}
                                  onError={handleImageError}
                                  onClick={() => handleClusterImageClick(cluster, image, medoidImage)}
                                  style={{cursor: 'pointer'}}
                                  title={isOutlier
                                    ? "Suggested outlier - Click to compare and decide"
                                    : "Click to compare with representative image"}
                                />
                              </div>
                            );
                          })}

                          {/* Empty cells to maintain grid structure */}
                          {Array.from({ length: 9 - rowImages.length }).map((_, idx) => (
                            <div key={`empty-${idx}`} className="cluster-image-cell empty"></div>
                          ))}
                        </div>
                      );
                    })}
                  </div>

                  {/* Pagination controls */}
                  {totalPages > 1 && (
                    <div className="cluster-pagination">
                      <button
                        className="pagination-btn"
                        disabled={currentPage === 1}
                        onClick={() => handleClusterPageChange(cluster.cluster_id, currentPage - 1)}
                      >
                        ← Previous
                      </button>
                      <span className="pagination-info">
                        Page {currentPage} of {totalPages}
                        {' '}
                        (Showing {((currentPage - 1) * imagesPerClusterPage) + 1}-{Math.min(currentPage * imagesPerClusterPage, totalImages)} of {totalImages} images)
                      </span>
                      <button
                        className="pagination-btn"
                        disabled={currentPage === totalPages}
                        onClick={() => handleClusterPageChange(cluster.cluster_id, currentPage + 1)}
                      >
                        Next →
                      </button>
                    </div>
                  )}
                </div>
              );
            })}

            {/* Re-cluster button */}
            {Object.keys(clusterFeedback).length > 0 && (
              <button
                className="recluster-button"
                onClick={handleRecluster}
              >
                Re-cluster with Feedback ({Object.keys(clusterFeedback).length} annotations)
              </button>
            )}
          </div>
        )
      ) : (
        /* Matching mode display */
        matchResults.length === 0 ? (
        <div className="no-results">
          <p>No matching results found. Please try uploading different image sets.</p>
        </div>
      ) : (
        <div className="collage-content">
          {matchResults.map((resultRow, rowIndex) => (
            <div key={`row-${rowIndex}`} className="result-row">
              <div className="query-image-container">
                {getImageUrl(resultRow.query_image) && (
                  <div className="image-with-original">
                    <img 
                      src={getImageUrl(resultRow.query_image)} 
                      alt={`Query ${rowIndex + 1}`} 
                      className="query-image cropped-image"
                      onError={handleImageError}
                      onClick={() => {
                        // Show original image in modal
                        if (resultRow.original_image_path) {
                          setSelectedMatch({
                            queryResult: resultRow,
                            match: null,
                            showOriginal: true
                          });
                          setShowDialog(true);
                        }
                      }}
                      style={{ cursor: resultRow.original_image_path ? 'pointer' : 'default' }}
                    />
                    <div className="image-label">
                      Query Image (Cropped)
                      {resultRow.original_image_path && <span className="click-hint">Click to see original</span>}
                    </div>
                  </div>
                )}
              </div>

              <div className="gallery-matches">
                {(resultRow.matches || [])
                  .filter(match => getImageUrl(match.image_path)) 
                  .map((match, matchIndex) => {
                    const feedback = getFeedbackForPair(resultRow.query_image_id, match.gallery_image_id);
                    
                    return (
                      <div key={`match-${rowIndex}-${matchIndex}`} className="gallery-image-container">
                        {/* Quick feedback buttons - moved to corners */}
                        <div 
                          className={`quick-feedback-btn-corner correct ${feedback && feedback.isCorrect ? 'selected' : ''}`}
                          title={feedback && feedback.isCorrect ? "Already marked as correct" : "Mark as correct match"}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleQuickFeedback(resultRow.query_image_id, match.gallery_image_id, true);
                          }}
                        >
                          ✓
                        </div>
                        <div 
                          className={`quick-feedback-btn-corner incorrect ${feedback && !feedback.isCorrect ? 'selected' : ''}`}
                          title={feedback && !feedback.isCorrect ? "Already marked as incorrect" : "Mark as incorrect match"}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleQuickFeedback(resultRow.query_image_id, match.gallery_image_id, false);
                          }}
                        >
                          ✗
                        </div>
                        
                        <img 
                          src={getImageUrl(match.image_path, match.session_id)} 
                          alt={`Match ${matchIndex + 1}`} 
                          className={`gallery-image cropped-image ${feedback ? (feedback.isCorrect ? 'correct-match' : 'incorrect-match') : ''}`}
                          onError={handleImageError}
                          onClick={() => handleGalleryImageClick(resultRow, match)}
                        />
                        
                        <div className="match-info">
                          <div className="match-score">Score: {match.score.toFixed(2)}</div>
                          <div className="match-id">ID: {match.id || 'Unknown'}</div>
                          {feedback && (
                            <div className={`match-feedback ${feedback.isCorrect ? 'correct' : 'incorrect'}`}>
                              {feedback.isCorrect ? '✓ Correct' : '✗ Incorrect'}
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}
                  
                {/* Show message when no matches are found */}
                {(!resultRow.matches || resultRow.matches.length === 0) && (
                  <div className="no-animals-detected">
                    {/* <div className="no-detection-icon">🔍</div> */}
                    <div className="no-detection-message">
                      <h3>No animals detected</h3>
                      <p>MegaDetector did not find any animals in this query image.</p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )
    )}

    {showDialog && selectedMatch && (
        <div
          className="match-dialog-overlay"
          onClick={(e) => {
            // Close modal when clicking outside (on overlay), but not when clicking modal content
            if (e.target === e.currentTarget) {
              setShowDialog(false);
            }
          }}
        >
          <div className="match-dialog">
            <div className="match-dialog-header">
              <h2>{selectedMatch.showOriginal ? 'Original Query Image' : selectedMatch.clusterMode ? 'Compare With Representative Image': 'Compare Images'}</h2>
              <button className="close-button" onClick={() => setShowDialog(false)}>×</button>
            </div>
            <div className="match-dialog-content">
              {selectedMatch.showOriginal ? (
                <div className="original-image-display">
                  <img 
                    src={getImageUrl(selectedMatch.queryResult.original_image_path)} 
                    alt="Original Query" 
                    onError={handleImageError}
                    className="original-display-image"
                  />
                  <p>Original uploaded image before cropping</p>
                </div>
              ) : (
                <>
                  {/* Cluster context info - Enhancement 1 */}
                  {selectedMatch.clusterMode && (
                    <div className="cluster-context-info">
                      <div className="context-item">
                        <strong>Cluster ID:</strong> {selectedMatch.clusterId}
                      </div>
                      <div className="context-item">
                        <strong>Iteration:</strong> {selectedMatch.iteration}
                      </div>
                      <div className="context-item">
                        <strong>Similarity score:</strong> {selectedMatch.match.score !== null && selectedMatch.match.score !== undefined
                          ? selectedMatch.match.score.toFixed(3)
                          : 'N/A'}
                      </div>
                      {selectedMatch.match.is_outlier_suggestion && (
                        <div className="context-item" style={{color: '#FFA500', fontWeight: 'bold'}}>
                          <strong>Status:</strong> Suggested Outlier
                        </div>
                      )}
                    </div>
                  )}

                  <div className="match-comparison">
                    <div className="comparison-image">
                      <img
                        src={getImageUrl(selectedMatch.queryResult.query_image)}
                        alt="Query"
                        onError={handleImageError}
                      />
                      <div>
                        {selectedMatch.clusterMode ? 'Representative Image' : 'Query Image (Cropped)'}
                      </div>
                    </div>
                    <div className="comparison-image">
                      <img
                        src={getImageUrl(selectedMatch.match.image_path, selectedMatch.match.session_id)}
                        alt="Match"
                        onError={handleImageError}
                      />
                      <div>
                        {selectedMatch.clusterMode
                          ? `Selected Image (ID: ${selectedMatch.match.id})`
                          : `Match Image (ID: ${selectedMatch.match.id})`}
                      </div>
                    </div>
                  </div>
                  <div className="match-details">
                    {!selectedMatch.clusterMode && (
                      <p>Confidence score: <strong>{selectedMatch.match.score.toFixed(2)}</strong></p>
                    )}
                    
                    {dialogFeedbackSubmitted && !isChangingFeedback ? (
                      <div className="feedback-submitted">
                        <p>Your feedback:
                          <strong>
                            {(() => {
                              // Check clustering mode or matching mode
                              if (selectedMatch.clusterMode) {
                                const currentFeedback = clusterFeedback[selectedMatch.match.gallery_image_id];
                                return currentFeedback ?
                                  (currentFeedback.isCorrect ? 'This is a correct match' : 'This is an incorrect match') :
                                  'No feedback given';
                              } else {
                                const currentFeedback = getFeedbackForPair(
                                  selectedMatch.queryResult.query_image_id,
                                  selectedMatch.match.gallery_image_id
                                );
                                return currentFeedback ?
                                  (currentFeedback.isCorrect ? 'This is a correct match' : 'This is an incorrect match') :
                                  'No feedback given';
                              }
                            })()}
                          </strong>
                        </p>
                        <button
                          className="change-feedback-button"
                          onClick={() => setIsChangingFeedback(true)}
                        >
                          Change My Feedback
                        </button>
                      </div>
                    ) : (
                      <div className="feedback-section">
                        <p>Is this match correct?</p>
                        <div className="feedback-buttons">
                          <button 
                            className="feedback-button correct" 
                            onClick={() => handleFeedback(true)}
                          >
                            Yes
                          </button>
                          <button 
                            className="feedback-button incorrect" 
                            onClick={() => handleFeedback(false)}
                          >
                            No
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default Collage;