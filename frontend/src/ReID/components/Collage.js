import React, { useState, useEffect, useCallback, useRef } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import './Collage.css';
import Header from "../../Common/Header.js";
import { apiFetch } from "../../Common/session";
import ZoomableImage from './ZoomableImage';

// Clustering feedback is one entry per answered (image, representative) pair, mirroring the
// server's cluster_feedback rows: an image can hold answers against several representatives.
const feedbackKey = (imageId, medoidId) => `${imageId}:${medoidId}`;
// The server treats a pair as undirected (a new answer replaces the earlier one either way round), so
// an answer given when the roles were reversed - the current representative answered against the
// previous one - is stored as representative:image. Look both ways.
const feedbackFor = (map, imageId, medoidId) =>
  map[feedbackKey(imageId, medoidId)] || map[feedbackKey(medoidId, imageId)];
const fileName = (p) => (p || '').split('/').pop();   // "originals/query/IMG_0421.JPG" -> "IMG_0421.JPG"
const feedbackRowsToMap = (rows) => {
  const map = {};
  (Array.isArray(rows) ? rows : []).forEach(r => {
    map[feedbackKey(r.image_id, r.medoid_id)] = { imageId: r.image_id, medoidId: r.medoid_id, isCorrect: r.is_correct, iteration: r.iteration, source: r.source };
  });
  return map;
};
// Gender labels a finalised cluster may carry; must match CLUSTER_GENDERS in reid.py
const CLUSTER_GENDERS = ['Male', 'Female', 'Lactating Female', 'Cub', 'Unknown'];
// Local ID Matching: open candidates shown per cluster, and how many the server sends at most
// (must match LOCAL_MATCH_CANDIDATES_SENT in reid.py; Infinity = no cap, the server sends them all)
const LOCAL_MATCH_SHOWN = 9;
const LOCAL_MATCH_SENT = Infinity;
// Rows the system applies when it writes them (finalise lock rows, Local ID Matching must-links) are
// not pending answers: they do not count for Recluster and do not block the downloads
const isPendingAnswer = (f) => f.source !== 'finalize' && f.source !== 'local_match';

const Collage = () => {
  const location = useLocation();
  const navigate = useNavigate();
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
  
  const [isChangingFeedback, setIsChangingFeedback] = useState(false);

  // Clustering mode state
  const [clusteringMode, setClusteringMode] = useState(false);
  const [clusterResults, setClusterResults] = useState([]);
  const [currentIteration, setCurrentIteration] = useState(0);
  const [clusterFeedback, setClusterFeedback] = useState({});  // {"imageId:medoidId": {imageId, medoidId, isCorrect}}
  const answersInFlight = useRef(new Set());                   // "imageId:medoidId" of grid answers whose save / undo request is running
  const expectedIteration = useRef(null);                      // the round a recluster started from this page should produce
  const [clusterSummary, setClusterSummary] = useState(null);  // Summary stats from API
  const [finalized, setFinalized] = useState({});          // {cluster_label: gender | null}, mirrored from the server
  const [collapsed, setCollapsed] = useState(new Set());   // cluster numbers shown as one header line
  const [frozen, setFrozen] = useState(null);              // null, or { firstLabel } once the identities are frozen
  const [isFreezing, setIsFreezing] = useState(false);     // a Freeze request is running

  // Pagination state - per cluster pagination for large clusters
  const [clusterImagePage, setClusterImagePage] = useState({});  // {clusterId: currentPage}
  const imagesPerClusterPage = 45;  // 5 rows × 9 images = 45 images per page

  // Download state
  const [isDownloadingImages, setIsDownloadingImages] = useState(false);
  const [isDownloadingRepresentatives, setIsDownloadingRepresentatives] = useState(false);
  const [downloadMenuOpen, setDownloadMenuOpen] = useState(false);   // the "Download" dropdown in the header

  // Merge clusters state
  const [mergeMode, setMergeMode] = useState(false);
  const [sourceCluster, setSourceCluster] = useState(null);
  const [allClusterSimilarities, setAllClusterSimilarities] = useState({}); // Pre-computed similarities
  const [mergeTopK, setMergeTopK] = useState(10);
  const [mergeTargets, setMergeTargets] = useState({});   // {target cluster_id: representative} chosen under sourceCluster
  const [isLoadingSimilarities, setIsLoadingSimilarities] = useState(false);

  // Local ID Matching state
  const [matchMode, setMatchMode] = useState(false);
  const [matchData, setMatchData] = useState(null);         // GET /reid/local-match: candidates and images as sent, plus `full`
  const [matchMatched, setMatchMatched] = useState({});     // {cluster_id: [{image_id, similarity, removable}]}
  const [matchBlocked, setMatchBlocked] = useState({});     // {cluster_id: [image_ids]} a rule keeps out of that row
  const [matchRejected, setMatchRejected] = useState({});   // {cluster_id: [image_ids]} rejected for that row
  const [isLoadingMatch, setIsLoadingMatch] = useState(false);
  const [matchBusy, setMatchBusy] = useState(false);        // a select / deselect / reject request is running

  useEffect(() => {
    // Redirect if no session ID
    if (!sessionId) {
      navigate('/');
      return;
    }
  }, [sessionId, navigate]);

  const fetchResults = useCallback(async () => {
    try {
      console.log(`Fetching results for session: ${sessionId} (attempt ${pollingCount + 1})`);
      const response = await apiFetch(`${API_BASE_URL}/reid/results/${sessionId}`, {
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
          // Finalised clusters arrive minimised; the header toggle can expand them
          const fin = {};
          (data.clusters || []).forEach(c => { if (c.is_finalized) fin[c.cluster_id] = c.gender ?? null; });
          setFinalized(fin);
          // Frozen session: the clusters numbered frozen_first_label or above are the new identities,
          // and they arrive minimised as well
          const firstNew = data.frozen ? data.frozen_first_label : null;
          setFrozen(data.frozen ? { firstLabel: firstNew } : null);
          const newIds = firstNew === null
            ? []
            : (data.clusters || []).filter(c => c.cluster_id >= firstNew).map(c => c.cluster_id);
          setCollapsed(new Set([...Object.keys(fin).map(Number), ...newIds]));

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

        setProcessing(false);

        // A recluster started from this page that ended without its new round failed on the server;
        // the session is back at the previous round
        if (expectedIteration.current !== null && (data.iteration ?? 0) < expectedIteration.current) {
          alert('The recluster did not complete; the session is unchanged at its previous round. Check the server log.');
        }
        expectedIteration.current = null;

        // Fetch feedback data once processing is complete
        try {
          const feedbackEndpoint = `${API_BASE_URL}/reid/cluster-feedback?session_id=${sessionId}`;

          const feedbackResponse = await apiFetch(feedbackEndpoint, {
            credentials: 'include'
          });
          if (feedbackResponse.ok) {
            const feedbackData = await feedbackResponse.json();
            console.log("Fetched feedback data:", feedbackData);

            if (data.clustering_mode || data.clusters) {
              // Clustering feedback - feedbackData has {feedback: [...]} structure
              const feedbackMap = feedbackRowsToMap(feedbackData.feedback || feedbackData);
              setClusterFeedback(feedbackMap);
              console.log("Loaded cluster feedback:", feedbackMap);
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
    navigate('/');
  };

  // The Download dropdown closes on a click anywhere outside it
  useEffect(() => {
    if (!downloadMenuOpen) return undefined;
    const onMouseDown = (e) => {
      if (!e.target.closest('.download-menu')) setDownloadMenuOpen(false);
    };
    document.addEventListener('mousedown', onMouseDown);
    return () => document.removeEventListener('mousedown', onMouseDown);
  }, [downloadMenuOpen]);

  const handleDownloadResults = async () => {
    try {
      const endpoint = `${API_BASE_URL}/reid/download-clustering-results/${sessionId}?iteration=${currentIteration}`;

      const res = await apiFetch(endpoint, {
        method: 'GET',
        credentials: 'include'
      });
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `clustering_results_${sessionId}_iter${currentIteration}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (error) {
      console.error("Error downloading results:", error);
      alert("Failed to download results. Please try again.");
    }
  };

  // A Local ID Matching select is applied when it is written, so it is not a pending answer. One case
  // still needs a recluster: an outlier that earlier "yes" answers link to an image now placed in a
  // cluster stays an outlier until then (summary.linked_outliers, counted by the server).
  const linkedOutliers = clusterSummary?.linked_outliers ?? 0;
  const reclusterForLinked = linkedOutliers > 0
    && Object.values(clusterFeedback).some(f => f.iteration === currentIteration && f.source === 'local_match');

  // Answers given in the round on screen are not reflected in the clustering until a Recluster
  // (a "no" in particular leaves the image in its cluster folder). Refuse the image downloads until then.
  const blockIfFeedbackPending = () => {
    const pending = Object.values(clusterFeedback).filter(f => f.iteration === currentIteration && isPendingAnswer(f)).length;
    if (pending === 0 && !reclusterForLinked) return false;
    if (pending > 0) {
      alert(`You have ${pending} answer${pending === 1 ? '' : 's'} from this round that the clustering does not reflect yet. ` +
            `Click "Re-cluster with Feedback" first, then download.`);
    } else {
      alert(`${linkedOutliers} outlier${linkedOutliers === 1 ? ' is' : 's are'} linked by earlier answers to an image now placed in a cluster. ` +
            `Click "Re-cluster with Feedback" first, then download.`);
    }
    return true;
  };

  const handleDownloadImages = async () => {
    if (blockIfFeedbackPending()) return;
    try {
      setIsDownloadingImages(true);

      const endpoint = `${API_BASE_URL}/reid/download-clustering-images/${sessionId}?iteration=${currentIteration}`;

      const res = await apiFetch(endpoint, {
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

  // One original photo per finalised cluster (the representative), flat zip, Tiger_<cluster>_<G>_<Left|Right>_<file> (gender letter, medoid flank)
  const handleDownloadRepresentatives = async () => {
    if (blockIfFeedbackPending()) return;
    if ((clusterSummary?.finalized_clusters ?? 0) === 0) {
      alert('No finalised clusters yet. Finalise a cluster (tick on its representative) first.');
      return;
    }
    try {
      setIsDownloadingRepresentatives(true);
      const endpoint = `${API_BASE_URL}/reid/download-representatives/${sessionId}?iteration=${currentIteration}`;
      const res = await apiFetch(endpoint, { method: 'GET', credentials: 'include' });
      if (!res.ok) {
        const errorText = await res.text();
        throw new Error(`Download failed: ${res.status} - ${errorText}`);
      }
      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `representatives_${sessionId}_iter${currentIteration}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (error) {
      console.error("Error downloading representatives:", error);
      alert(`Failed to download representatives: ${error.message}`);
    } finally {
      setIsDownloadingRepresentatives(false);
    }
  };

  // Clustering mode handlers
  const handleClusterFeedback = async (imageId, medoidId, isCorrect) => {
    const key = feedbackKey(imageId, medoidId);
    const previousEntry = clusterFeedback[key];
    setClusterFeedback(prev => ({
      ...prev,
      [key]: { imageId: parseInt(imageId), medoidId, isCorrect }
    }));
    // Every click is saved on its own; Recluster does not re-send. The server replies with the rows
    // it kept (a "yes" on a suggested outlier drops its earlier "yes" for another representative),
    // and the page mirrors that. On failure the click is undone and the user asked to retry.
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/cluster-feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          feedback: [{ image_id: parseInt(imageId), medoid_id: medoidId, is_correct: isCorrect }]
        })
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();
      setClusterFeedback(feedbackRowsToMap(data.feedback));
    } catch (error) {
      console.error('Saving feedback failed:', error);
      setClusterFeedback(prev => {
        const next = { ...prev };
        if (previousEntry) next[key] = previousEntry; else delete next[key];
        return next;
      });
      alert('Saving your feedback failed. Please click it again.');
    }
  };

  // Undo of one answer of this round: POST /reid/cluster-feedback-undo deletes that one row. The entry
  // is taken out at once and the server's rows are mirrored; on failure it is put back.
  // Called from handleGridAnswer only.
  const undoClusterFeedback = async (imageId, medoidId) => {
    const keys = [feedbackKey(imageId, medoidId), feedbackKey(medoidId, imageId)];
    const previous = keys.map(k => clusterFeedback[k]);
    setClusterFeedback(prev => {
      const next = { ...prev };
      keys.forEach(k => { delete next[k]; });
      return next;
    });
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/cluster-feedback-undo`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, image_id: parseInt(imageId), medoid_id: medoidId })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      const data = await response.json();
      setClusterFeedback(feedbackRowsToMap(data.feedback));
    } catch (error) {
      console.error('Undoing feedback failed:', error);
      setClusterFeedback(prev => {
        const next = { ...prev };
        keys.forEach((k, i) => { if (previous[i]) next[k] = previous[i]; });
        return next;
      });
      alert(`Could not undo your answer: ${error.message}`);
    }
  };

  // Tick / cross in the results grid. A second click on the lit one undoes that answer, but only an
  // answer the user gave in the round on screen (source 'user', this iteration). A lit tick or cross
  // from an earlier round, or one the system wrote, is already applied: a click on it does nothing.
  // Any other click saves the answer as before. While a pair's request runs, further clicks on that
  // pair are ignored, so a double-click cannot save and undo in a race. The compare dialog and the
  // keys do not come through here: there Y is always yes and N always no.
  const handleGridAnswer = async (imageId, medoidId, isCorrect) => {
    const key = feedbackKey(imageId, medoidId);
    if (answersInFlight.current.has(key)) return;
    const existing = feedbackFor(clusterFeedback, imageId, medoidId);
    const sameAnswer = !!existing && existing.isCorrect === isCorrect;
    const undoable = sameAnswer && existing.iteration === currentIteration && (existing.source ?? 'user') === 'user';
    if (sameAnswer && !undoable) return;
    answersInFlight.current.add(key);
    try {
      if (undoable) await undoClusterFeedback(imageId, medoidId);
      else await handleClusterFeedback(imageId, medoidId, isCorrect);
    } finally {
      answersInFlight.current.delete(key);
    }
  };

  const handleRecluster = async () => {
    if (Object.values(clusterFeedback).filter(isPendingAnswer).length === 0 && !reclusterForLinked) {
      alert("Please provide some feedback first by marking images as correct (✓) or incorrect (✗)");
      return;
    }

    try {
      setProcessing(true);
      setProcessingStatus('processing');
      setClusterResults([]);  // Clear old results immediately to show processing screen

      // Feedback is already on the server, one row per click; refinement reads it from there.
      const response = await apiFetch(`${API_BASE_URL}/reid/refine-clustering`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ session_id: sessionId })
      });

      if (response.status === 409) {
        // Another recluster of this session is running (a second tab, or someone on the same login):
        // say so and wait for that one; its results show when it has finished
        let detail = 'This session is already being processed';
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep the default */ }
        alert(detail);
      } else {
        if (!response.ok) {
          throw new Error('Failed to refine clustering');
        }

        const result = await response.json();
        console.log('Refinement started:', result);
        expectedIteration.current = result.next_iteration;   // fetchResults reports it if this round never arrives
      }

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
      if ((clusterSummary?.finalized_clusters ?? 0) < 2) {
        alert('Merging needs at least two finalised clusters. Finalise them first (tick on the representative).');
        return;
      }
      // Entering merge mode - fetch all similarities
      try {
        setIsLoadingSimilarities(true);
        const response = await apiFetch(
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
      setMergeTargets({});
    }
  };

  const handleCancelMerge = () => {
    setMergeMode(false);
    setSourceCluster(null);
    setAllClusterSimilarities({});
    setMergeTargets({});
  };

  const handleSelectSourceCluster = (cluster) => {
    setSourceCluster(cluster);
    setMergeTargets({}); // Clear any previous selection
  };

  // ✓ under a cluster toggles that representative's cluster in the selection. One source row at a time:
  // while a selection exists under cluster A, ✓ under any other cluster is refused.
  const handleSelectTargetRepresentative = (cluster, representative) => {
    if (sourceCluster && sourceCluster.cluster_id !== cluster.cluster_id && Object.keys(mergeTargets).length > 0) {
      alert(`Finish or cancel the selection under Cluster ${sourceCluster.cluster_id} first.`);
      return;
    }
    const next = { ...mergeTargets };
    if (next[representative.cluster_id]) delete next[representative.cluster_id];
    else next[representative.cluster_id] = representative;
    setMergeTargets(next);
    setSourceCluster(Object.keys(next).length ? cluster : null);
  };

  // Merge dialog: Select / Deselect are the grid's ✓ split into two actions (page state, applied by
  // Confirm, undone by Cancel Merge); nothing is written. Same one-source-row rule as the grid.
  const selectMergeTarget = (clusterId, rep) => {
    if (!rep) return;
    if (sourceCluster && sourceCluster.cluster_id !== clusterId && Object.keys(mergeTargets).length > 0) return;
    setSourceCluster(clusterResults.find(c => c.cluster_id === clusterId));
    setMergeTargets(prev => ({ ...prev, [rep.cluster_id]: rep }));
  };
  const deselectMergeTarget = (clusterId, rep) => {
    if (!rep || sourceCluster?.cluster_id !== clusterId || !mergeTargets[rep.cluster_id]) return;
    const next = { ...mergeTargets };
    delete next[rep.cluster_id];
    setMergeTargets(next);
    if (Object.keys(next).length === 0) setSourceCluster(null);
  };

  const handleConfirmMerge = async () => {
    const targetIds = Object.keys(mergeTargets).map(Number);
    if (!sourceCluster || targetIds.length === 0) return;
    const ids = [sourceCluster.cluster_id, ...targetIds];
    const genders = new Set(ids.map(id => finalized[id]).filter(Boolean));
    let text = `Merge Cluster ${sourceCluster.cluster_id} with ${targetIds.map(id => `Cluster ${id}`).join(', ')}?\n\n`
      + ids.map(id => `Cluster ${id}: ${finalized[id] || 'gender not set'}`).join('\n');
    if (genders.size > 1) {
      text += '\n\nTheir genders differ: they will be cleared. Pick the merged cluster\'s gender after reclustering.';
    }
    text += '\n\nThis cannot be undone once reclustered.';
    if (!window.confirm(text)) return;

    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/merge-clusters`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({ session_id: sessionId, cluster_ids: ids })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      const result = await response.json();
      if (!result.success) {
        alert(result.message);          // selection kept, so the user can change it
        return;
      }
      alert(result.message);
      setClusterFeedback(feedbackRowsToMap(result.feedback));
      if (result.gender_cleared) {
        setFinalized(prev => {
          const next = { ...prev };
          ids.forEach(id => { if (id in next) next[id] = null; });
          return next;
        });
      }
      // Exit merge mode and return to normal clustering view
      setMergeMode(false);
      setSourceCluster(null);
      setAllClusterSimilarities({});
      setMergeTargets({});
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
      const response = await apiFetch(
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

  // The image shown as a cluster's representative: the user's choice while the server still deems
  // it valid (representative_image_id), else the computed medoid. Display only.
  const medoidOf = (cluster) => cluster.images.find(img => img.image_id === cluster.medoid_image_id);
  const representativeOf = (cluster) =>
    cluster.images.find(img => img.image_id === cluster.representative_image_id) || medoidOf(cluster);

  const handleClusterImageClick = (cluster, image, leftImage, extra = {}) => {
    console.log("cluster image clicked", image);

    // The left pane shows the representative handed in. Opening the chosen image itself compares it
    // against the computed medoid instead, which is what its feedback is about.
    let left = leftImage;
    let leftCaption = left.image_id === cluster.medoid_image_id ? 'Representative Image' : 'Representative Image (chosen)';
    if (image.image_id === left.image_id) {
      left = medoidOf(cluster) || left;
      leftCaption = 'Computed representative';
    }

    setSelectedMatch({
      queryResult: {
        query_image: left.image_path,
        query_image_id: left.image_id,
        original_image_path: left.original_image_path,
        crop_box: left.crop_box,
      },
      leftCaption,
      match:{
        image_path: image.image_path,
        original_image_path: image.original_image_path,
        crop_box: image.crop_box,
        gallery_image_id: image.image_id,
        id: image.image_id,
        score: image.similarity_to_medoid || null,
        is_outlier_suggestion: image.is_outlier_suggestion || false,
        ml_with_medoid: image.ml_with_medoid || false,
      },
      clusterMode: true,
      clusterId: cluster.cluster_id,
      medoidId: cluster.medoid_image_id,
      iteration: currentIteration,
      ...extra                       // merge view: { mergeRep }
    });

    // Only the answer given for THIS cluster's representative counts
    const existingFeedback = feedbackFor(clusterFeedback, image.image_id, cluster.medoid_image_id);
    setDialogFeedbackSubmitted(!!existingFeedback);
    setIsChangingFeedback(false);

    setShowDialog(true)

  };

  // Merge view: open another cluster's shown representative against this cluster's. The similarities
  // endpoint returns only the crop, so the full frame and the detector box come from that image's
  // entry in clusterResults (absent -> the crop, as before).
  const openMergeRepresentative = (cluster, rep, leftImage) => {
    const full = clusterResults.find(c => c.cluster_id === rep.cluster_id)
      ?.images.find(img => img.image_id === rep.image_id);
    handleClusterImageClick(cluster, {
      ...(full || {}),
      image_id: rep.image_id,
      image_path: rep.image_path,
      similarity_to_medoid: rep.similarity,
      is_outlier_suggestion: false
    }, leftImage, { mergeRep: rep });
  };

  // Merge view: clusters already rejected against this one (a CL row between the two computed
  // medoids, either way round) are not offered again. rep.image_id is the picture shown, which may
  // be a chosen representative; feedback rows refer to the medoid, so the filter uses that id.
  const hasClWith = (medoidId, imageId) =>
    clusterFeedback[feedbackKey(imageId, medoidId)]?.isCorrect === false ||
    clusterFeedback[feedbackKey(medoidId, imageId)]?.isCorrect === false;
  const mergeCandidates = (cluster) =>
    (allClusterSimilarities[cluster.cluster_id] || [])
      .filter(rep => !hasClWith(cluster.medoid_image_id, rep.medoid_image_id ?? rep.image_id));

  // ----- Local ID Matching -----
  // The server lists, per finalised cluster, the outliers that may join it (GET /reid/local-match).
  // A tick places one (select), a second click on its lit tick takes it out again (deselect), the cross
  // on a candidate hides it from that cluster's row (reject; no feedback row is written).
  const applyMatchSets = (data) => {
    setMatchMatched(data.matched || {});
    setMatchBlocked(data.blocked || {});
    setMatchRejected(data.rejected || {});
  };

  const loadLocalMatch = async () => {
    const response = await apiFetch(`${API_BASE_URL}/reid/local-match/${sessionId}`, { credentials: 'include' });
    if (!response.ok) {
      let detail = `HTTP ${response.status}`;
      try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
      throw new Error(detail);
    }
    const data = await response.json();
    // full[cluster]: the server sent as many candidates as it sends at most, so it may hold more
    const full = {};
    Object.entries(data.candidates || {}).forEach(([id, sent]) => { full[id] = sent.length >= LOCAL_MATCH_SENT; });
    setMatchData({ ...data, full });
    applyMatchSets(data);
  };

  const handleMatchMode = async () => {
    if ((clusterSummary?.finalized_clusters ?? 0) < 1) {
      alert('Local ID Matching needs at least one finalised cluster. Finalise one first (tick on its representative).');
      return;
    }
    try {
      setIsLoadingMatch(true);
      await loadLocalMatch();
      setMatchMode(true);
    } catch (error) {
      console.error('Opening Local ID Matching failed:', error);
      alert(`Could not open Local ID Matching: ${error.message}`);
    } finally {
      setIsLoadingMatch(false);
    }
  };

  // Leaving re-reads results and feedback, so the grid, the header counts and the feedback map show
  // the images matched meanwhile
  const handleExitMatchMode = async () => {
    setMatchMode(false);
    setMatchData(null);
    setShowDialog(false);
    await fetchResults();
  };

  // "Freeze the Identities": every outlier no cluster claims becomes an identity of its own, and the
  // session is closed for answers, reclustering, merging and matching. The first call only counts
  // (confirm: false), for the confirm text; the second one does it. There is no undo.
  const handleFreeze = async () => {
    if (isFreezing || matchBusy) return;
    const call = async (confirm) => {
      const response = await apiFetch(`${API_BASE_URL}/reid/freeze-identities`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, confirm })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      return response.json();
    };
    setIsFreezing(true);
    try {
      const preview = await call(false);
      const named = preview.outliers - preview.skipped;
      const text = `Freeze the identities of this session?\n\n`
        + `${named} outlier${named === 1 ? '' : 's'} become ${preview.identities} new identit${preview.identities === 1 ? 'y' : 'ies'}`
        + ` (${preview.groups} of them groups linked by earlier answers).\n`
        + `${preview.skipped} skipped: linked to a cluster or contradictory; they stay under Unknowns.\n\n`
        + `After this the session takes no more answers, reclustering, merging or matching.\n`
        + `This cannot be undone.`;
      if (!window.confirm(text)) return;
      await call(true);
      await handleExitMatchMode();
    } catch (error) {
      console.error('Freezing the identities failed:', error);
      alert(`Freeze the Identities: ${error.message}`);
    } finally {
      setIsFreezing(false);
    }
  };

  // A cluster's candidates still open: not kept out by a rule, not rejected for this cluster. An image
  // placed in any cluster is taken out of every list when it is placed (handleMatchAction).
  const matchOpenCandidates = (clusterId) => {
    const hidden = new Set([...(matchBlocked[clusterId] || []), ...(matchRejected[clusterId] || [])]);
    const info = matchData?.images || {};
    return (matchData?.candidates?.[clusterId] || [])
      .filter(([imageId]) => !hidden.has(imageId))
      .map(([imageId, similarity]) => ({
        ...(info[imageId] || {}), image_id: imageId, similarity_to_medoid: similarity, matched: false
      }));
  };
  // What a cluster's row shows: the images matched to it, then the first LOCAL_MATCH_SHOWN open candidates
  const matchRow = (cluster) => {
    const info = matchData?.images || {};
    const matched = (matchMatched[cluster.cluster_id] || []).map(m => ({
      ...(info[m.image_id] || {}), image_id: m.image_id, similarity_to_medoid: m.similarity, matched: true, removable: m.removable
    }));
    return [...matched, ...matchOpenCandidates(cluster.cluster_id).slice(0, LOCAL_MATCH_SHOWN)];
  };

  // One action on (cluster, image): 'select', 'deselect' or 'reject'. Clicks are ignored while a
  // request runs, so a double-click on a tick cannot select an image and deselect it again.
  // Returns true when the server applied it.
  const handleMatchAction = async (clusterId, imageId, action) => {
    if (matchBusy || !matchData) return false;
    setMatchBusy(true);
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/local-match`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, cluster_label: clusterId, image_id: imageId, action })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      const data = await response.json();
      applyMatchSets(data);
      setClusterFeedback(feedbackRowsToMap(data.feedback));
      // A placed image is a candidate nowhere any more
      const candidates = action === 'select'
        ? Object.fromEntries(Object.entries(matchData.candidates || {})
            .map(([id, sent]) => [id, sent.filter(c => c[0] !== imageId)]))
        : (matchData.candidates || {});
      // A row that has used up what was sent, while the server may hold more
      const short = Object.entries(candidates).some(([id, sent]) => {
        if (!matchData.full?.[id]) return false;
        const hidden = new Set([...((data.blocked || {})[id] || []), ...((data.rejected || {})[id] || [])]);
        return sent.filter(c => !hidden.has(c[0])).length < LOCAL_MATCH_SHOWN;
      });
      // A deselected image goes back among the candidates, and a short row needs more: list afresh
      if (action === 'deselect' || short) await loadLocalMatch();
      else setMatchData(prev => ({ ...prev, candidates }));
      return true;
    } catch (error) {
      console.error('Local ID Matching action failed:', error);
      alert(`Local ID Matching: ${error.message}`);
      return false;
    } finally {
      setMatchBusy(false);
    }
  };

  // Compare dialog for a row item, against the cluster's representative
  const openMatchItem = (cluster, item) =>
    handleClusterImageClick(cluster, item, representativeOf(cluster),
      { matchItem: { matched: !!item.matched, removable: !!item.removable } });

  // Dialog buttons and keys: act on the open image. With `andNext` (Enter and N, as on the clustering
  // page; and always after a reject, because the image leaves the row) the dialog then opens the next
  // image of that cluster's row, or closes when there is none. Without it the dialog stays on the
  // image and shows its new state. The step waits for the server's answer, because every action
  // changes the row.
  const matchDialogAction = async (action, andNext) => {
    const cluster = clusterResults.find(c => c.cluster_id === selectedMatch.clusterId);
    if (!cluster) return;
    const imageId = selectedMatch.match.gallery_image_id;
    const open = matchOpenCandidates(cluster.cluster_id);
    const at = open.findIndex(item => item.image_id === imageId);
    const row = matchRow(cluster);
    // After a candidate: the candidate behind it (also when that one is not among the nine shown yet).
    // After a matched image: whatever follows it in the row.
    const next = at >= 0 ? open[at + 1] : row[row.findIndex(item => item.image_id === imageId) + 1];
    const ok = await handleMatchAction(cluster.cluster_id, imageId, action);
    if (!ok) return;
    if (andNext || action === 'reject') {
      if (next) openMatchItem(cluster, next);
      else setShowDialog(false);
    } else {
      const matched = action === 'select';
      setSelectedMatch(prev => prev && ({ ...prev, matchItem: { matched, removable: matched } }));
    }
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
    } catch (error) {
      console.error("Error submitting feedback:", error);
      alert(`Error submitting feedback: ${error.message}`);
    }
  };

  // Visual representative: a member in the medoid's must-link component, chosen in the dialog;
  // null restores the computed one. Display only, feedback stays keyed on the medoid. The server
  // validates and answers with what it will show; the cluster is updated in place (no refetch).
  const handleSetRepresentative = async (clusterId, imageId) => {
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/cluster-representative`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, cluster_label: clusterId, image_id: imageId })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      const data = await response.json();
      const withChoice = (c) => ({
        ...c,
        representative_image_id: data.representative_image_id,
        representative_is_custom: data.representative_is_custom
      });
      setClusterResults(prev => prev.map(c => (c.cluster_id === clusterId ? withChoice(c) : c)));
      const cluster = clusterResults.find(c => c.cluster_id === clusterId);
      return cluster ? withChoice(cluster) : null;
    } catch (error) {
      console.error('Setting the representative failed:', error);
      alert(`Could not change the representative: ${error.message}`);
      return null;
    }
  };

  // Dialog button: make the open image the representative, then reopen the dialog on it so the
  // captions reflect the change (it is then compared against the computed medoid).
  const chooseAsRepresentative = async () => {
    const imageId = selectedMatch.match.gallery_image_id;
    const updated = await handleSetRepresentative(selectedMatch.clusterId, imageId);
    if (!updated) return;
    const image = updated.images.find(img => img.image_id === imageId);
    if (image) handleClusterImageClick(updated, image, representativeOf(updated));
  };

  // Tick / cross on a cluster's representative. The server writes or deletes the lock rows and the
  // finalisation; the page then re-reads results and feedback, which also re-applies the collapsed set.
  const handleFinalize = async (clusterId, value) => {
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/finalize-cluster`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, cluster_label: clusterId, finalized: value })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      await fetchResults();
    } catch (error) {
      console.error('Finalising failed:', error);
      alert(`Could not ${value ? 'finalise' : 'un-finalise'} the cluster: ${error.message}`);
    }
  };
  const toggleCollapsed = (clusterId) => setCollapsed(prev => {
    const next = new Set(prev);
    if (next.has(clusterId)) next.delete(clusterId); else next.add(clusterId);
    return next;
  });
  // Gender of a finalised cluster; the server validates and answers with the finalised set
  const handleSetGender = async (clusterId, gender) => {
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/cluster-gender`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, cluster_label: clusterId, gender })
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try { detail = (await response.json()).detail || detail; } catch (e) { /* keep status */ }
        throw new Error(detail);
      }
      const data = await response.json();
      const fin = {};
      (data.finalized || []).forEach(r => { fin[r.cluster_label] = r.gender ?? null; });
      setFinalized(fin);
    } catch (error) {
      console.error('Setting gender failed:', error);
      alert(`Could not save the gender: ${error.message}`);
    }
  };
  const genderSelect = (clusterId) => (
    <select
      className="gender-select"
      value={finalized[clusterId] || ''}
      onChange={(e) => handleSetGender(clusterId, e.target.value || null)}
      title="Gender of this individual"
    >
      <option value="">— gender —</option>
      {CLUSTER_GENDERS.map(g => <option key={g} value={g}>{g}</option>)}
    </select>
  );

  // Keyboard shortcuts in the clustering compare dialog. Left/Right step through the current
  // cluster's images in grid order (members, then suggested outliers, all pages), or in merge
  // mode through the representatives shown for the cluster, in their order; Y / N answer (in merge
  // mode: pick / clear the merge target); Enter answers yes and steps on; Escape closes.
  // In Local ID Matching the keys mean the same: the arrows walk the cluster's row, Y selects the open
  // candidate, Enter selects it and steps on, N rejects it (or takes a matched image out again) and
  // steps on.
  useEffect(() => {
    if (!showDialog || !selectedMatch || !selectedMatch.clusterMode) return undefined;

    const cluster = clusterResults.find(c => c.cluster_id === selectedMatch.clusterId);
    if (!cluster) return undefined;
    const items = mergeMode
      ? mergeCandidates(cluster)
      : matchMode
        ? matchRow(cluster)
        : cluster.images.filter(img => img.image_id !== cluster.medoid_image_id);
    const index = items.findIndex(item => item.image_id === selectedMatch.match.gallery_image_id);
    const openAt = (i) => {
      if (i < 0 || i >= items.length) return;
      if (mergeMode) openMergeRepresentative(cluster, items[i], representativeOf(cluster));
      else if (matchMode) openMatchItem(cluster, items[i]);
      else handleClusterImageClick(cluster, items[i], representativeOf(cluster));
    };

    // A finalised cluster takes no answers from the keyboard either; arrows still walk its images
    const locked = !mergeMode && ((cluster.cluster_id in finalized) || !!frozen);
    const answerYes = () => { if (locked) return; mergeMode ? selectMergeTarget(cluster.cluster_id, selectedMatch.mergeRep) : handleFeedback(true); };
    const answerNo = () => { if (locked) return; mergeMode ? deselectMergeTarget(cluster.cluster_id, selectedMatch.mergeRep) : handleFeedback(false); };
    const openIsMatched = !!selectedMatch.matchItem?.matched;   // Local ID Matching: the open image is already matched

    const onKeyDown = (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
      // Local ID Matching: the same keys as below. Y selects, Enter selects and moves to the next image,
      // N rejects (on a matched image: removes) and moves to the next image. The move is made inside
      // matchDialogAction once the server has answered, because every action changes the row; the
      // arrows and Escape fall through to the switch.
      if (matchMode && ['y', 'Y', 'n', 'N', 'Enter'].includes(e.key)) {
        if (e.key === 'n' || e.key === 'N') matchDialogAction(openIsMatched ? 'deselect' : 'reject', true);
        else if (!openIsMatched) matchDialogAction('select', e.key === 'Enter');
        else if (e.key === 'Enter') openAt(index + 1);
        e.preventDefault();
        return;
      }
      switch (e.key) {
        case 'ArrowRight': openAt(index + 1); break;
        case 'ArrowLeft':  openAt(index - 1); break;
        case 'y': case 'Y': answerYes(); break;
        case 'n': case 'N': answerNo(); openAt(index + 1); break;
        case 'Enter': answerYes(); openAt(index + 1); break;
        case 'Escape': setShowDialog(false); break;
        default: return;
      }
      e.preventDefault();   // arrows would scroll, Enter would re-click a focused Yes/No button
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [showDialog, selectedMatch, clusterResults, clusterFeedback, mergeMode, allClusterSimilarities, mergeTargets, sourceCluster, finalized, matchMode, matchData, matchMatched, matchBlocked, matchRejected, matchBusy, frozen]);   // eslint-disable-line react-hooks/exhaustive-deps

  // Images the reviewer rejected (CL) in the previous iteration, highlighted in purple wherever they
  // now sit, so a moved image is recognisable. Rows keep the iteration they were given in.
  const rejectedLastRound = new Set(
    Object.values(clusterFeedback)
      .filter(f => !f.isCorrect && f.iteration === currentIteration - 1)
      .map(f => f.imageId)
  );
  // Lock rows written by finalising a cluster, and the must-links of Local ID Matching, are not pending
  // answers: they enable nothing and block nothing
  const userAnswerCount = Object.values(clusterFeedback).filter(isPendingAnswer).length;
  // Frozen session: the clusters Freeze created (numbered frozen.firstLabel or above). The server sorts
  // clusters by number, so they come after all the others and the first of them is the lowest
  const newIdentities = frozen ? clusterResults.filter(c => c.cluster_id >= frozen.firstLabel) : [];
  const firstNewIdentity = newIdentities.length ? newIdentities[0].cluster_id : null;

  // Dialog, clustering results only: the open image may become the representative when it is in
  // the medoid's must-link component and is neither the medoid nor the current representative.
  const dialogCluster = showDialog && selectedMatch?.clusterMode
    ? clusterResults.find(c => c.cluster_id === selectedMatch.clusterId)
    : null;
  const canChooseRepresentative = !!dialogCluster && !mergeMode && !!selectedMatch.match.ml_with_medoid
    && selectedMatch.match.gallery_image_id !== dialogCluster.representative_image_id
    && selectedMatch.match.gallery_image_id !== dialogCluster.medoid_image_id;
  const dialogFinalized = !!dialogCluster && (dialogCluster.cluster_id in finalized);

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
            This may take several minutes depending on the number of images.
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
          <h1>
            {clusteringMode ? `Clustering Results - Iteration ${currentIteration}` : 'Re-Identification Results'}
            {frozen && (
              <span
                className="frozen-badge"
                title="The identities are frozen. Answers, reclustering, merging and matching are disabled."
              >
                identities frozen
              </span>
            )}
          </h1>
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
              <span className="stat-separator">|</span>
              <span className="stat-item">
                <strong>Finalised:</strong> {clusterSummary.finalized_clusters ?? 0}
              </span>
            </div>
          )}
        </div>
        <div className="action-buttons">
          {clusteringMode && !mergeMode && !matchMode && !frozen && (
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
          {clusteringMode && !mergeMode && !matchMode && !frozen && (
            <button
              className="local-match-button"
              onClick={handleMatchMode}
              disabled={isLoadingMatch}
              title="Match outliers to the finalised clusters"
            >
              {isLoadingMatch ? 'Loading...' : 'Local ID Matching'}
            </button>
          )}
          {clusteringMode && matchMode && (
            <button
              className="cancel-merge-button"
              onClick={handleExitMatchMode}
              title="Back to the clustering results"
            >
              Exit Matching
            </button>
          )}
          {clusteringMode && matchMode && (
            <button
              className="freeze-button"
              onClick={handleFreeze}
              disabled={isFreezing || matchBusy}
              title="Assign an identity to each remaining outlier and lock the session"
            >
              {isFreezing ? 'Freezing...' : 'Freeze the Identities'}
            </button>
          )}
          {clusteringMode && (
            <div className="download-menu">
              <button
                className="download-images-button"
                onClick={() => setDownloadMenuOpen(open => !open)}
                disabled={isDownloadingImages || isDownloadingRepresentatives}
                title="Download the images, the representatives or the metadata"
              >
                {isDownloadingImages || isDownloadingRepresentatives ? (
                  <>
                    <span className="button-spinner"></span>
                    Preparing Download...
                  </>
                ) : (
                  'Download ▾'
                )}
              </button>
              {downloadMenuOpen && (
                <div className="download-menu-list">
                  {!mergeMode && !matchMode && (
                    <button
                      type="button"
                      className="download-menu-item"
                      onClick={() => { setDownloadMenuOpen(false); handleDownloadImages(); }}
                      title="Download all images by cluster folder: finalised clusters at the root, the rest under Nonfinalized/"
                    >
                      Images (ZIP)
                    </button>
                  )}
                  {!mergeMode && !matchMode && (
                    <button
                      type="button"
                      className="download-menu-item"
                      onClick={() => { setDownloadMenuOpen(false); handleDownloadRepresentatives(); }}
                      title="Download one original photo per finalised cluster (the representative)"
                    >
                      Representatives (ZIP)
                    </button>
                  )}
                  <button
                    type="button"
                    className="download-menu-item"
                    onClick={() => { setDownloadMenuOpen(false); handleDownloadResults(); }}
                  >
                    Metadata (JSON)
                  </button>
                </div>
              )}
            </div>
          )}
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
              {clusterResults.filter(c => c.cluster_id in finalized).map((cluster) => {
                const representativeImage = representativeOf(cluster);
                const similarClusters = mergeCandidates(cluster);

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
                                {representativeImage && (
                                  <>
                                    <img
                                      src={getImageUrl(representativeImage.image_path)}
                                      alt="Representative"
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
                              // The same representative can be listed under several clusters; only the
                              // instance under the source cluster is the selection.
                              const isSelected = sourceCluster?.cluster_id === cluster.cluster_id
                                && !!mergeTargets[rep.cluster_id];
                              const otherRowActive = !!sourceCluster && sourceCluster.cluster_id !== cluster.cluster_id
                                && Object.keys(mergeTargets).length > 0;

                              return (
                                <div key={rep.image_id} className="cluster-image-cell">
                                  {/* Feedback buttons - only allow one selection */}
                                  <div
                                    className={`quick-feedback-btn-corner correct ${isSelected ? 'selected' : ''}`}
                                    title={otherRowActive
                                      ? `Finish or cancel the selection under Cluster ${sourceCluster.cluster_id} first`
                                      : `Select Cluster ${rep.cluster_id} to merge (similarity: ${rep.similarity.toFixed(2)})`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleSelectTargetRepresentative(cluster, rep);
                                    }}
                                  >
                                    ✓
                                  </div>

                                  <img
                                    src={getImageUrl(rep.image_path)}
                                    alt={`Cluster ${rep.cluster_id} Representative`}
                                    className={`cluster-image ${isSelected ? 'correct-match' : ''}`}
                                    onError={handleImageError}
                                    onClick={() => openMergeRepresentative(cluster, rep, representativeImage)}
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
              {sourceCluster && Object.keys(mergeTargets).length > 0 && (
                <button
                  className="recluster-button confirm-merge-button"
                  onClick={handleConfirmMerge}
                >
                  Merge Cluster {sourceCluster.cluster_id} with {Object.keys(mergeTargets).map(id => `Cluster ${id}`).join(', ')}
                </button>
              )}
            </div>
          )
        ) : matchMode ? (
          /* Local ID Matching: each finalised cluster with the images matched to it and its open candidates */
          <div className="clustering-content">
            {clusterResults.filter(c => c.cluster_id in finalized).map((cluster) => {
              const representativeImage = representativeOf(cluster);
              const items = matchRow(cluster);
              const matchedCount = items.filter(item => item.matched).length;

              return (
                <div key={`match-cluster-${cluster.cluster_id}`} className="cluster-card">
                  <div className="cluster-header">
                    <h2>Cluster {cluster.cluster_id}</h2>
                    <span className="finalized-badge">finalised</span>
                    <span className="cluster-count">
                      ({matchedCount} matched here, {items.length - matchedCount} candidates shown)
                    </span>
                  </div>

                  <div className="cluster-images-grid">
                    {/* Rows of 10 (representative + 9 images), as in the clustering view */}
                    {Array.from({ length: Math.ceil(items.length / 9) || 1 }).map((_, rowIndex) => {
                      const rowItems = items.slice(rowIndex * 9, rowIndex * 9 + 9);

                      return (
                        <div key={`row-${rowIndex}`} className="cluster-row">
                          {rowIndex === 0 ? (
                            <div className="medoid-cell">
                              {representativeImage && (
                                <>
                                  <img
                                    src={getImageUrl(representativeImage.image_path)}
                                    alt="Representative"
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

                          {rowItems.map((item) => (
                            <div key={item.image_id} className="cluster-image-cell">
                              {/* Tick: select a candidate; a second click on the lit tick of a matched image deselects it */}
                              <div
                                className={`quick-feedback-btn-corner correct ${item.matched ? 'selected' : ''}`}
                                title={!item.matched
                                  ? `Select: place this image in Cluster ${cluster.cluster_id}`
                                  : item.removable
                                    ? `Matched to Cluster ${cluster.cluster_id}. Click again to deselect.`
                                    : `Matched to Cluster ${cluster.cluster_id}. Cannot be deselected: other answers link it to the cluster.`}
                                onClick={() => {
                                  if (!item.matched) handleMatchAction(cluster.cluster_id, item.image_id, 'select');
                                  else if (item.removable) handleMatchAction(cluster.cluster_id, item.image_id, 'deselect');
                                }}
                              >
                                ✓
                              </div>
                              {/* Cross: reject a candidate for this cluster. A matched image has none */}
                              {!item.matched && (
                                <div
                                  className="quick-feedback-btn-corner incorrect"
                                  title={`Reject: hide this image from Cluster ${cluster.cluster_id}'s row`}
                                  onClick={() => handleMatchAction(cluster.cluster_id, item.image_id, 'reject')}
                                >
                                  ✗
                                </div>
                              )}

                              <img
                                src={getImageUrl(item.image_path)}
                                alt={`Image ${item.image_id}`}
                                className={`cluster-image ${item.matched ? 'correct-match' : ''}`}
                                onError={handleImageError}
                                onClick={() => openMatchItem(cluster, item)}
                                style={{ cursor: 'pointer' }}
                                title="Click to compare with the representative"
                              />
                            </div>
                          ))}

                          {/* Empty cells to maintain grid structure */}
                          {Array.from({ length: 9 - rowItems.length }).map((_, idx) => (
                            <div key={`empty-${idx}`} className="cluster-image-cell empty"></div>
                          ))}
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          /* Normal clustering display */
          <div className="clustering-content">
            {clusterResults.map((cluster) => {
              const isFinal = cluster.cluster_id in finalized;
              const isCollapsed = collapsed.has(cluster.cluster_id);
              // Frozen session: one line before the first of the new identities (they have the highest numbers)
              const separator = cluster.cluster_id === firstNewIdentity
                ? (
                  <div key="new-identities" className="new-identities-heading">
                    New identities from Freeze ({newIdentities.length}): outliers no cluster claimed. Expand one, tick to finalise, then set its gender.
                  </div>
                )
                : null;
              const header = (
                <div className="cluster-header">
                  <button
                    type="button"
                    className="collapse-toggle"
                    onClick={() => toggleCollapsed(cluster.cluster_id)}
                    title={isCollapsed ? 'Expand' : 'Minimise'}
                  >
                    {isCollapsed ? '▸' : '▾'}
                  </button>
                  <h2>Cluster {cluster.cluster_id}</h2>
                  {isFinal && <span className="finalized-badge">finalised</span>}
                  {isFinal && isCollapsed && genderSelect(cluster.cluster_id)}
                  <span className="cluster-count">({cluster.images.length} images total)</span>
                </div>
              );
              if (isCollapsed) {
                return [separator, <div key={`cluster-${cluster.cluster_id}`} className="cluster-card collapsed">{header}</div>];
              }
              const { images: paginatedImages, totalPages, currentPage, totalImages } = getPaginatedClusterImages(cluster);
              const representativeImage = representativeOf(cluster);

              return [separator, (
                <div key={`cluster-${cluster.cluster_id}`} className="cluster-card">
                  {header}

                  <div className="cluster-images-grid">
                    {/* Display images in rows of 10 (medoid + 9 images) */}
                    {Array.from({ length: Math.ceil(paginatedImages.length / 9) || 1 }).map((_, rowIndex) => {
                      const startIdx = rowIndex * 9;
                      const rowImages = paginatedImages.slice(startIdx, startIdx + 9);

                      return (
                        <div key={`row-${rowIndex}`} className="cluster-row">
                          {/* Medoid in leftmost column */}
                          {rowIndex === 0 ? (
                            <div className="medoid-cell">
                              {representativeImage && (
                                <>
                                  <img
                                    src={getImageUrl(representativeImage.image_path)}
                                    alt="Representative"
                                    className="medoid-image"
                                    onError={handleImageError}
                                  />
                                  <div className="image-label">
                                    Representative
                                    {cluster.representative_is_custom && (
                                      <span className="representative-chosen">
                                        {' '}(chosen){' '}
                                        <button
                                          type="button"
                                          className="link-button"
                                          onClick={() => handleSetRepresentative(cluster.cluster_id, null)}
                                          title="Show the computed representative again"
                                        >
                                          use computed
                                        </button>
                                      </span>
                                    )}
                                  </div>
                                  {isFinal && genderSelect(cluster.cluster_id)}
                                  <div
                                    className={`quick-feedback-btn-corner correct ${isFinal ? 'selected' : ''}`}
                                    title={isFinal ? 'Finalised' : "Finalise: lock all current members of this cluster. Give any 'no' first and recluster, then finalise."}
                                    onClick={() => handleFinalize(cluster.cluster_id, true)}
                                  >
                                    ✓
                                  </div>
                                  {isFinal && (
                                    <div
                                      className="quick-feedback-btn-corner incorrect"
                                      title="Un-finalise this cluster (removes its lock)"
                                      onClick={() => handleFinalize(cluster.cluster_id, false)}
                                    >
                                      ✗
                                    </div>
                                  )}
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
                            // Only the answer given for THIS cluster's representative is shown here
                            const feedback = feedbackFor(clusterFeedback, image.image_id, cluster.medoid_image_id);
                            const isOutlier = image.is_outlier_suggestion;
                            const isLock = !!feedback && feedback.source === 'finalize';   // written by finalising, not an answer
                            const isRelevantFeedback = !!feedback && !isLock;
                            // In the representative's must-link component through earlier answers (ml_with_medoid)
                            // or locked by finalisation, with no direct answer: light green, above the purple.
                            const linked = !isRelevantFeedback && (isLock || !!image.ml_with_medoid);
                            const rejectedBefore = !isRelevantFeedback && !linked && rejectedLastRound.has(image.image_id);

                            return (
                              <div key={image.image_id} className={`cluster-image-cell ${isOutlier ? 'outlier-cell' : ''}`}>
                                {/* Outlier badge */}
                                {isOutlier && <span className="outlier-badge">Suggested</span>}

                                {!isFinal && !frozen && (<>
                                {/* Feedback buttons */}
                                <div
                                  className={`quick-feedback-btn-corner correct ${isRelevantFeedback && feedback.isCorrect ? 'selected' : ''}`}
                                  title={isOutlier
                                    ? "Merge this outlier into the cluster"
                                    : "Mark as correct (same individual as representative)"}
                                  onClick={() => handleGridAnswer(image.image_id, cluster.medoid_image_id, true)}
                                >
                                  ✓
                                </div>
                                <div
                                  className={`quick-feedback-btn-corner incorrect ${isRelevantFeedback && !feedback.isCorrect ? 'selected' : ''}`}
                                  title={isOutlier
                                    ? "Reject this outlier from the cluster"
                                    : "Mark as incorrect (different individual)"}
                                  onClick={() => handleGridAnswer(image.image_id, cluster.medoid_image_id, false)}
                                >
                                  ✗
                                </div>
                                </>)}

                                <img
                                  src={getImageUrl(image.image_path)}
                                  alt={`Image ${image.image_id}`}
                                  className={`cluster-image
                                    ${isOutlier ? 'outlier-suggestion' : ''}
                                    ${linked ? 'linked-match' : ''}
                                    ${rejectedBefore ? 'rejected-last-round' : ''}
                                    ${isRelevantFeedback ? (feedback.isCorrect ? 'correct-match' : 'incorrect-match') : ''}`}
                                  onError={handleImageError}
                                  onClick={() => handleClusterImageClick(cluster, image, representativeImage)}
                                  style={{cursor: 'pointer'}}
                                  title={linked
                                    ? "Linked to the representative through earlier answers (indirectly). Click to compare."
                                    : rejectedBefore
                                      ? "You rejected this image last round - Click to compare"
                                      : isOutlier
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
              )];
            })}

            {/* Re-cluster button (a frozen session cannot recluster) */}
            {!frozen && (userAnswerCount > 0 || reclusterForLinked) && (
              <button
                className="recluster-button"
                onClick={handleRecluster}
              >
                Re-cluster with Feedback ({userAnswerCount} annotations)
              </button>
            )}
          </div>
        )
      ) : (
        /* Matching sessions: the old matching view is gone; Global ID Matching will replace it */
        <div className="no-results">
          <p>Matching results are not available.</p>
        </div>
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
              <h2>{selectedMatch.clusterMode ? 'Compare With Representative Image': 'Compare Images'}</h2>
              <button className="close-button" onClick={() => setShowDialog(false)}>×</button>
            </div>
            <div className="match-dialog-content">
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
                      {selectedMatch.clusterMode && mergeMode && (
                        <div className="comparison-cluster">Cluster {selectedMatch.clusterId}</div>
                      )}
                      <ZoomableImage
                        src={getImageUrl(selectedMatch.clusterMode && selectedMatch.queryResult.original_image_path
                          ? selectedMatch.queryResult.original_image_path   // full frame in clustering mode
                          : selectedMatch.queryResult.query_image)}
                        alt="Query"
                        onError={handleImageError}
                        focus={selectedMatch.clusterMode ? selectedMatch.queryResult.crop_box : null}
                      />
                      <div className="comparison-caption">
                        {selectedMatch.clusterMode ? selectedMatch.leftCaption : 'Query Image (Cropped)'}
                      </div>
                      <div className="comparison-filename">
                        {fileName(selectedMatch.queryResult.original_image_path || selectedMatch.queryResult.query_image)}
                      </div>
                    </div>
                    <div className="comparison-image">
                      {selectedMatch.clusterMode && mergeMode && selectedMatch.mergeRep && (
                        <div className="comparison-cluster">Cluster {selectedMatch.mergeRep.cluster_id}</div>
                      )}
                      <ZoomableImage
                        src={getImageUrl(selectedMatch.clusterMode && selectedMatch.match.original_image_path
                          ? selectedMatch.match.original_image_path
                          : selectedMatch.match.image_path, selectedMatch.match.session_id)}
                        alt="Match"
                        onError={handleImageError}
                        focus={selectedMatch.clusterMode ? selectedMatch.match.crop_box : null}
                      />
                      <div className="comparison-caption">
                        {selectedMatch.clusterMode
                          ? `Selected Image (ID: ${selectedMatch.match.id})`
                          : `Match Image (ID: ${selectedMatch.match.id})`}
                      </div>
                      <div className="comparison-filename">
                        {fileName(selectedMatch.match.original_image_path || selectedMatch.match.image_path)}
                      </div>
                    </div>
                  </div>
                  <div className="match-details">
                    {!selectedMatch.clusterMode && (
                      <p>Confidence score: <strong>{selectedMatch.match.score.toFixed(2)}</strong></p>
                    )}
                    
                    {mergeMode ? (
                      <div className="feedback-section">
                        <p>
                          {sourceCluster?.cluster_id === selectedMatch.clusterId
                            && selectedMatch.mergeRep && mergeTargets[selectedMatch.mergeRep.cluster_id]
                            ? `Cluster ${selectedMatch.mergeRep.cluster_id} selected to merge with Cluster ${selectedMatch.clusterId}`
                            : `Select Cluster ${selectedMatch.mergeRep?.cluster_id ?? '?'} to merge with Cluster ${selectedMatch.clusterId}?`}
                        </p>
                        <div className="feedback-buttons">
                          <button
                            className="feedback-button correct"
                            onClick={() => selectMergeTarget(selectedMatch.clusterId, selectedMatch.mergeRep)}
                          >
                            Select
                          </button>
                          <button
                            className="feedback-button incorrect"
                            onClick={() => deselectMergeTarget(selectedMatch.clusterId, selectedMatch.mergeRep)}
                          >
                            Deselect
                          </button>
                        </div>
                      </div>
                    ) : matchMode ? (
                      <div className="feedback-section">
                        <p>
                          {selectedMatch.matchItem?.matched
                            ? `Matched to Cluster ${selectedMatch.clusterId}`
                            : `Is this the individual of Cluster ${selectedMatch.clusterId}?`}
                        </p>
                        <div className="feedback-buttons">
                          {selectedMatch.matchItem?.matched ? (
                            <button
                              className="feedback-button incorrect"
                              disabled={matchBusy || !selectedMatch.matchItem.removable}
                              title={selectedMatch.matchItem.removable
                                ? 'Take this image out of the cluster again'
                                : 'Other answers still link this image to the cluster'}
                              onClick={() => matchDialogAction('deselect', false)}
                            >
                              Remove
                            </button>
                          ) : (
                            <>
                              <button
                                className="feedback-button correct"
                                disabled={matchBusy}
                                onClick={() => matchDialogAction('select', false)}
                              >
                                Select
                              </button>
                              <button
                                className="feedback-button incorrect"
                                disabled={matchBusy}
                                onClick={() => matchDialogAction('reject', true)}
                              >
                                Reject
                              </button>
                            </>
                          )}
                        </div>
                      </div>
                    ) : frozen ? (
                      <div className="feedback-submitted">
                        <p>The identities are frozen; no more answers.</p>
                      </div>
                    ) : dialogFinalized ? (
                      <div className="feedback-submitted">
                        <p>This cluster is finalised; its members take no more answers.</p>
                      </div>
                    ) : dialogFeedbackSubmitted && !isChangingFeedback ? (
                      <div className="feedback-submitted">
                        <p>Your feedback:
                          <strong>
                            {(() => {
                              const currentFeedback = feedbackFor(clusterFeedback, selectedMatch.match.gallery_image_id, selectedMatch.medoidId);
                              return currentFeedback ?
                                (currentFeedback.isCorrect ? 'This is a correct match' : 'This is an incorrect match') :
                                'No feedback given';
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
                    {canChooseRepresentative && (
                      <button
                        className="change-feedback-button"
                        onClick={chooseAsRepresentative}
                        title="Show this photo as the cluster's representative. Display only: feedback stays against the computed one."
                      >
                        Use as representative
                      </button>
                    )}
                    {selectedMatch.clusterMode && (
                      <p className="key-hints">
                        {mergeMode
                          ? '← → previous / next representative · Y select · N deselect · Enter select and next · Esc close'
                          : matchMode
                            ? '← → previous / next image · Y select · N reject and next (on a matched image: remove and next) · Enter select and next · Esc close'
                            : '← → previous / next image · Y yes · N no · Enter yes and next · Esc close'}
                      </p>
                    )}
                  </div>
                </>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default Collage;