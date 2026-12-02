import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import './LandingPage.css';
import Header from "../../Common/Header.js";
import { apiFetch, handleUnauthorized } from "../../Common/session";

// The session list's Delete button is hidden for now: deleting fails for some sessions, and the fix is
// planned for a later version. Set to true to show it again; the handler and the route are unchanged.
const SESSION_DELETE_ENABLED = false;

const LandingPage = () => {
  const [selectedModel, setSelectedModel] = useState('miewid');
  const [selectedSpecies, setSelectedSpecies] = useState('');
  const [speciesList, setSpeciesList] = useState([]);
  const [clusteringMode, setClusteringMode] = useState(true); // NEW: Clustering mode toggle
  const [querySetFile, setQuerySetFile] = useState(null);
  const [queryPreCropped, setQueryPreCropped] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [sessions, setSessions] = useState([]);
  const [showSessions, setShowSessions] = useState(false);
  
  const navigate = useNavigate();
  const API_BASE_URL = process.env.REACT_APP_API_BASE_URL;

  // Fetch species list on component mount
  useEffect(() => {
    const fetchSpecies = async () => {
      try {
        const response = await apiFetch(`${API_BASE_URL}/reid/species`, {
          credentials: 'include'
        });
        
        if (response.ok) {
          const data = await response.json();
          setSpeciesList(data.species || []);
        }
      } catch (error) {
        console.error("Error fetching species:", error);
      }
    };
    
    fetchSpecies();
  }, [API_BASE_URL]);

  // Fetch user sessions
  useEffect(() => {
    const fetchSessions = async () => {
      try {
        const response = await apiFetch(`${API_BASE_URL}/reid/sessions`, {
          credentials: 'include'
        });
        
        if (response.ok) {
          const data = await response.json();
          setSessions(data.sessions || []);
        }
      } catch (error) {
        console.error("Error fetching sessions:", error);
      }
    };
    
    fetchSessions();
  }, [API_BASE_URL]);

  const handleModelChange = (event) => {
    const modelType = event.target.value;
    setSelectedModel(modelType);
    setErrorMessage('');
    
    // Reset selections when model changes
    setSelectedSpecies('');
    setQuerySetFile(null);
  };

  const handleSpeciesChange = (event) => {
    const speciesId = event.target.value;
    setSelectedSpecies(speciesId);
    setErrorMessage('');
    
    // Reset file selections when species changes
    setQuerySetFile(null);
  };

  const validateFile = (file) => {
    if (!file) return true;
    const fileName = file.name.toLowerCase();
    const supportedFormats = ['.zip', '.tar', '.tar.gz', '.tgz'];
    const isSupported = supportedFormats.some(ext => fileName.endsWith(ext)) || 
                       file.type.includes('gzip');
    return isSupported;
  };

  const handleQueryFileChange = (event) => {
    const file = event.target.files[0];
    if (!file) {
      setQuerySetFile(null);
      return;
    }
    
    if (validateFile(file)) {
      setQuerySetFile(file);
      setErrorMessage('');
    } else {
      setQuerySetFile(null);
      setErrorMessage('Query set must be in supported formats: .zip, .tar, .tar.gz, .tgz');
    }
  };

  const handleUpload = async () => {
    // Validation
    if (!selectedModel) {
      setErrorMessage('Please select a feature extraction model first');
      return;
    }

    if (!selectedSpecies) {
      setErrorMessage('Please select a species first');
      return;
    }

    if (!querySetFile) {
      setErrorMessage('Please upload a query set');
      return;
    }

    setIsUploading(true);
    setErrorMessage('');
    setUploadProgress(0);

    try {
      const formData = new FormData();
      formData.append('feature_model', selectedModel);
      formData.append('species_id', selectedSpecies);
      formData.append('clustering_mode', clusteringMode); // NEW: Include clustering mode
      formData.append('query_set', querySetFile);
      formData.append('query_pre_cropped', queryPreCropped);
      formData.append('consent', true);   // ReID data is kept unconditionally; there is no consent choice
      formData.append('clear_previous', false);

      const xhr = new XMLHttpRequest();
      xhr.withCredentials = true;
      
      xhr.upload.addEventListener('progress', (event) => {
        if (event.lengthComputable) {
          const percentComplete = Math.round((event.loaded / event.total) * 100);
          setUploadProgress(percentComplete);
        }
      });

      xhr.open('POST', `${API_BASE_URL}/reid/upload`);
      
      const response = await new Promise((resolve, reject) => {
        xhr.onload = () => {
          if (xhr.status === 401) {
            handleUnauthorized();
            reject(new Error('Session expired'));
          } else if (xhr.status >= 200 && xhr.status < 300) {
            try {
              resolve(JSON.parse(xhr.responseText));
            } catch (e) {
              reject(new Error('Invalid JSON response'));
            }
          } else {
            try {
              const errorData = JSON.parse(xhr.responseText);
              reject(new Error(errorData.detail || `HTTP error ${xhr.status}: ${xhr.statusText}`));
            } catch (e) {
              reject(new Error(`HTTP error ${xhr.status}: ${xhr.statusText}`));
            }
          }
        };
        xhr.onerror = () => reject(new Error('Network error'));
        xhr.send(formData);
      });

      navigate('/reid/collage', { state: { sessionId: response.session_id } });
    } catch (error) {
      setErrorMessage(`Upload failed: ${error.message}`);
      console.error('Upload error:', error);
    } finally {
      setIsUploading(false);
    }
  };

  const handleViewSession = (sessionId) => {
    navigate('/reid/collage', { state: { sessionId } });
  };

  const handleDeleteSession = async (sessionId, event) => {
    event.stopPropagation();
    
    if (!window.confirm("Are you sure you want to delete this session? This action cannot be undone.")) {
      return;
    }
    
    try {
      const response = await apiFetch(`${API_BASE_URL}/reid/sessions/${sessionId}`, {
        method: 'DELETE',
        credentials: 'include'
      });
      
      if (response.ok) {
        setSessions(sessions.filter(session => session.id !== sessionId));
      } else {
        const error = await response.json();
        alert(`Error deleting session: ${error.detail || 'Unknown error'}`);
      }
    } catch (error) {
      console.error("Error deleting session:", error);
      alert("Failed to delete session. Please try again.");
    }
  };

  const toggleSessions = () => {
    setShowSessions(!showSessions);
  };

  const getProcessingStatusDisplay = (status, progress) => {
    switch (status) {
      case 'uploading':
        return 'Uploading...';
      case 'processing':
        return `Processing (${progress}%)`;
      case 'completed':
        return 'Completed';
      case 'failed':
        return 'Failed';
      default:
        return status;
    }
  };

  return (
    <div className="reid-page-container">
      <Header activeLink="home" showNotification={false} />
      
      <div className="reid-landing-container">
        <div className="reid-landing-content">
          <h1>Wildlife Re-Identification</h1>
          <p>Upload query and gallery image sets to analyze and match wildlife images</p>

          {/* Model Selection */}
          <div className="species-selection">
            <h2>Step 1: Select Feature Extraction Model</h2>
            <select 
              value={selectedModel} 
              onChange={handleModelChange}
              disabled={isUploading}
              className="species-dropdown"
            >
              <option value="miewid">MiewID (Default)</option>
            </select>
            <div style={{ marginTop: '10px', fontSize: '14px', color: '#7f8c8d' }}>
              {selectedModel === 'miewid' && 
                'MiewID: Specialized model for individual wildlife identification'}
            </div>
          </div>

          {/* Species Selection */}
          <div className="species-selection">
            <h2>Step 2: Select Species</h2>
            <select 
              value={selectedSpecies} 
              onChange={handleSpeciesChange}
              disabled={isUploading}
              className="species-dropdown"
            >
              <option value="">-- Select a species --</option>
              {speciesList.map(species => (
                <option key={species.id} value={species.id}>
                  {species.name}
                </option>
              ))}
            </select>
          </div>

          {selectedSpecies && (
            <>
              {/* Mode Selection */}
              <div className="mode-selection">
                <h2>Step 3: Select Mode</h2>
                <div className="mode-options">
                  <div className="mode-option">
                    <input
                      type="radio"
                      id="clustering-mode"
                      name="reid-mode"
                      checked={clusteringMode}
                      onChange={() => setClusteringMode(true)}
                      disabled={isUploading}
                    />
                    <label htmlFor="clustering-mode">
                      <strong>Clustering Mode</strong>
                      <span className="mode-description">
                        Group similar images automatically (single folder upload)
                      </span>
                    </label>
                  </div>
                  <div className="mode-option">
                    <input
                      type="radio"
                      id="matching-mode"
                      name="reid-mode"
                      checked={!clusteringMode}
                      onChange={() => setClusteringMode(false)}
                      disabled
                    />
                    <label htmlFor="matching-mode">
                      <strong>Matching Mode (coming soon)</strong>
                      <span className="mode-description">
                        Match query images against a gallery (two folder upload)
                      </span>
                    </label>
                  </div>
                </div>
              </div>

              {/* Upload Section */}
              <div className="upload-section">
                <h2>{clusteringMode ? 'Step 4' : 'Step 5'}: Upload Images (Only Query Image Upload Supported as of Now)</h2>
                
                {/* Query Set Upload */}
                <div className="upload-box">
                  <h3>Query Set</h3>
                  <p>Upload an archive file containing query images</p>
                  <input
                    type="file"
                    id="query-set"
                    accept=".zip,.tar,.tar.gz,.tgz,application/gzip,application/x-gzip"
                    onChange={handleQueryFileChange}
                    disabled={isUploading}
                  />
                  <label htmlFor="query-set" className={querySetFile ? 'file-selected' : ''}>
                    {querySetFile ? querySetFile.name : 'Select Query Set Archive'}
                  </label>
                  
                  <div className="crop-option">
                    <input
                      type="checkbox"
                      id="query-pre-cropped"
                      checked={queryPreCropped}
                      onChange={(e) => setQueryPreCropped(e.target.checked)}
                      disabled={isUploading}
                    />
                    <label htmlFor="query-pre-cropped">
                      Images are already cropped (animals only)
                    </label>
                  </div>
                </div>
              </div>

              {errorMessage && <div className="error-message">{errorMessage}</div>}

              {isUploading && (
                <div className="progress-container">
                  <div className="progress-bar">
                    <div 
                      className="progress-fill"
                      style={{ width: `${uploadProgress}%` }}
                    ></div>
                  </div>
                  <div className="progress-text">{uploadProgress}% Uploaded</div>
                </div>
              )}

              <button
                className="upload-button"
                onClick={handleUpload}
                disabled={
                  !selectedModel ||
                  !selectedSpecies ||
                  !querySetFile ||
                  isUploading
                }
              >
                {isUploading ? 'Processing...' : (clusteringMode ? 'Start Clustering' : 'Start Re-Identification')}
              </button>
            </>
          )}
          
          {/* Previous Sessions */}
          {sessions.length > 0 && (
            <div className="previous-sessions">
              <button 
                className="toggle-sessions-button" 
                onClick={toggleSessions}
              >
                {showSessions ? 'Hide Previous Sessions' : 'Show Previous Sessions'}
              </button>
              
              {showSessions && (
                <div className="sessions-list">
                  <h3>Your Previous Sessions</h3>
                  <div className="sessions-grid">
                    <div className="session-header">
                      <div>Date</div>
                      <div>Species</div>
                      <div>Model</div>
                      <div>Status</div>
                      <div>Images</div>
                      <div>{SESSION_DELETE_ENABLED ? 'Actions' : ''}</div>
                    </div>
                    
                    {sessions.map(session => (
                      <div 
                        key={session.id} 
                        className="session-item"
                        onClick={() => session.processing_status === 'completed' && handleViewSession(session.id)}
                        style={{ cursor: session.processing_status === 'completed' ? 'pointer' : 'default' }}
                      >
                        <div>{session.created_at}</div>
                        <div>{session.species_name}</div>
                        <div>{session.feature_model === 'miewid' ? 'MiewID' : 'MegaDescriptor'}</div>
                        <div className={`status-${session.processing_status}`}>
                          {getProcessingStatusDisplay(session.processing_status, session.progress_percentage)}
                        </div>
                        <div>
                          Q:{session.query_count} 
                          {session.use_global_gallery ? ' | Global Gallery' : ` | G:${session.gallery_count}`}
                        </div>
                        <div className="session-actions">
                          {SESSION_DELETE_ENABLED && (
                            <button
                              className="delete-button"
                              onClick={(e) => handleDeleteSession(session.id, e)}
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default LandingPage;