import React, { useState, useEffect, useRef } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import './Annotate.css';
import Header from '../Common/Header';

function Annotate() {
  const { state } = useLocation();
  const navigate = useNavigate();

  const [imageUrl, setImageUrl] = useState(() => localStorage.getItem('annotateImageUrl'));
  const [currentImageID, setCurrentImageID] = useState(() => localStorage.getItem('annotateImageID'));
  const [imageLoaded, setImageLoaded] = useState(false);
  const [isClusterLoading, setIsClusterLoading] = useState(true);

  const [clusterMap, setClusterMap] = useState([]);
  const [mode, setMode] = useState('dots');
  const [boxes, setBoxes] = useState([]);
  const [selRect, setSelRect] = useState(null);

  const [isDrawing, setIsDrawing] = useState(false);
  const [startPoint, setStartPoint] = useState(null);

  const imageRef = useRef(null);

  useEffect(() => {
    const { file, id } = state || {};
    if (file && id) {
      const url = URL.createObjectURL(file);
      localStorage.setItem('annotateImageUrl', url);
      localStorage.setItem('annotateImageID', id.toString());
      setImageUrl(url);
      setCurrentImageID(id.toString());
    }
  }, [state]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  useEffect(() => {
    if (!currentImageID) return;
    setClusterMap([]);
    setIsClusterLoading(true);
    setImageLoaded(false);
  }, [currentImageID]);

  useEffect(() => {
    if (!currentImageID || !imageLoaded) return;

    fetch(`${process.env.REACT_APP_API_BASE_URL}/annotations?image_id=${currentImageID}`, {
      method: 'GET',
      credentials: 'include'
    })
      .then(res => res.json())
      .then(data => {
        setClusterMap(data.annotations || []);
        setIsClusterLoading(false);
      })
      .catch(console.error);
  }, [currentImageID, imageLoaded]);

  const handleImageClick = e => {
    if (mode !== 'dots' || !imageRef.current) return;
    const rect = imageRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setClusterMap(prev => [...prev, { x, y }]);
  };

  const handleDotClick = index => {
    if (mode !== 'dots') return;
    setClusterMap(prev => prev.filter((_, i) => i !== index));
  };

  const handleSave = async () => {
    if (!currentImageID) return;
    try {
      const res = await fetch(
        `${process.env.REACT_APP_API_BASE_URL}/annotations?image_id=${currentImageID}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'include',
          body: JSON.stringify(clusterMap)
        }
      );
      if (res.ok) alert('Changes saved!');
      else {
        const err = await res.json();
        alert('Save failed: ' + (err.detail || res.statusText));
      }
    } catch (err) {
      console.error(err);
      alert('Error saving.');
    }
  };

  const cropDots = () => {
    if (!selRect || selRect.width === 0) {
      alert('Select a region first.');
      return;
    }
    navigate('/region-view', {
      state: {
        imageUrl,
        currentImageID,
        selectionRect: selRect,
        scaleFactor: 10,
        displayedImageWidth: imageRef.current.clientWidth,
        displayedImageHeight: imageRef.current.clientHeight,
        clusterMap,
      }
    });
  };

  const cropBox = () => {
    if (!boxes.length) {
      alert('Draw a box first.');
      return;
    }
    const box = boxes[0];
    navigate('/region-view', {
      state: {
        imageUrl,
        currentImageID,
        selectionRect: box,
        scaleFactor: 10,
        displayedImageWidth: imageRef.current.clientWidth,
        displayedImageHeight: imageRef.current.clientHeight,
        clusterMap
      }
    });
  };

  const containerProps =
    mode === 'box'
      ? {
        onMouseDown: e => {
          if (!imageRef.current) return;
          const rect = imageRef.current.getBoundingClientRect();
          const x = e.clientX - rect.left;
          const y = e.clientY - rect.top;
          setStartPoint({ x, y });
          setIsDrawing(true);
        },
        onMouseMove: e => {
          if (!isDrawing || !startPoint || !imageRef.current) return;
          const rect = imageRef.current.getBoundingClientRect();
          const x = e.clientX - rect.left;
          const y = e.clientY - rect.top;
          const newBox = {
            x: Math.min(startPoint.x, x),
            y: Math.min(startPoint.y, y),
            width: Math.abs(x - startPoint.x),
            height: Math.abs(y - startPoint.y)
          };
          setBoxes([newBox]);
        },
        onMouseUp: () => {
          setIsDrawing(false);
          if (boxes.length && boxes[0].width > 10 && boxes[0].height > 10) {
            cropBox();
          } else {
            setBoxes([]);
          }
        }
      }
      : { onClick: handleImageClick };

  return (
    <div>
      <Header />
      <div className="annotation-controls">
        <button onClick={() => setMode('dots')} disabled={mode === 'dots'}>
          Dot Mode
        </button>
        <button onClick={() => setMode('box')} disabled={mode === 'box'}>
          Box Mode
        </button>
      </div>

      <div className="annotation-container-flex">
        <div className="instructions-box left">
          <h3>📝 How to Use This Tool</h3>
          <ul>
            <li><strong>Dot Mode:</strong> Click to add <span style={{ color: 'red' }}>red dots</span> marking bird locations.</li>
            <li>Click again to remove a dot.</li>
            <li><strong>Box Mode:</strong> Click and drag to draw a red box and zoom in instantly.</li>
          </ul>
        </div>

        <div className="annotation-container">
          <h2 className="annotation-title">Annotation</h2>

          {imageUrl && (
            <div
              className="image-2-container"
              style={{ position: 'relative', display: 'inline-block' }}
              {...containerProps}
            >
              <img
                ref={imageRef}
                src={imageUrl}
                alt="Annotate"
                className="large-image"
                onLoad={() => setImageLoaded(true)}
              />

              {imageLoaded && !isClusterLoading && (
                <svg
                  className="overlay"
                  width="100%"
                  height="100%"
                  style={{ position: 'absolute', top: 0, left: 0 }}
                >
                  {clusterMap.map((pt, i) => (
                    <rect
                      key={i}
                      x={pt.x}
                      y={pt.y}
                      width={1}
                      height={1}
                      fill="blue"
                      style={{
                        cursor: mode === 'dots' ? 'pointer' : 'default',
                        pointerEvents: mode === 'dots' ? 'auto' : 'none'
                      }}
                      onClick={e => {
                        if (mode === 'dots') {
                          e.stopPropagation();
                          handleDotClick(i);
                        }
                      }}
                    />
                  ))}
                </svg>
              )}

              {mode === 'box' &&
                boxes.map((box, i) => (
                  <div
                    key={i}
                    style={{
                      position: 'absolute',
                      left: box.x,
                      top: box.y,
                      width: box.width,
                      height: box.height,
                      border: '2px solid red',
                      backgroundColor: 'rgba(255, 0, 0, 0.2)',
                      pointerEvents: 'none'
                    }}
                  />
                ))}

              {mode === 'dots' && selRect && (
                <div
                  style={{
                    position: 'absolute',
                    border: '2px dashed red',
                    backgroundColor: 'rgba(255,0,0,0.2)',
                    left: selRect.x,
                    top: selRect.y,
                    width: selRect.width,
                    height: selRect.height,
                    pointerEvents: 'none'
                  }}
                />
              )}
            </div>
          )}
          {isClusterLoading && <div className="loader">Loading dots...</div>}

          <div className="action-buttons">
            <button className="save-button" onClick={handleSave}>
              Save Annotations
            </button>
            <button className="save-button" onClick={() => navigate('/upload')}>
              Upload Again
            </button>
            {mode === 'dots' && selRect?.width > 0 && (
              <button className="crop-button" onClick={cropDots}>
                Crop & Enlarge
              </button>
            )}
          </div>
        </div>

        <div className="instructions-box right">
          <h3>Enlarged Region</h3>
          <ul>
            <li>In box mode, zoom happens instantly after drawing.</li>
            <li>You can switch modes anytime.</li>
            <li>Don’t forget to <strong>save your annotations</strong>!</li>
          </ul>
        </div>
      </div>
    </div>
  );
}

export default Annotate;
