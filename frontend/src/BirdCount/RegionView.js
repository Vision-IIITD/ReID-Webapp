import React, { useState, useEffect, useRef } from 'react';
import { useLocation } from 'react-router-dom';
import Header from '../Common/Header';
import './RegionView.css';

function RegionView() {
  const { state } = useLocation();
  const canvasRef = useRef(null);

  const {
    imageUrl,
    selectionRect,
    currentImageID,
    scaleFactor = 4, // Default fallback
    displayedImageWidth,
    displayedImageHeight,
    clusterMap: initialMap = []
  } = state || {};

  const [clusterMap, setClusterMap] = useState(initialMap);
  const [isReady, setIsReady] = useState(false);
  const [adjustedScale, setAdjustedScale] = useState(scaleFactor);

  const redraw = () => {
    if (!imageUrl || !selectionRect || !canvasRef.current) return;

    const img = new Image();
    img.src = imageUrl;
    img.onload = () => {
      const canvas = canvasRef.current;

      // Dynamically calculate max allowed scale to fit within 80% of viewport
      const maxWidth = window.innerWidth * 0.8;
      const maxHeight = window.innerHeight * 0.8;
      const rawWidth = selectionRect.width;
      const rawHeight = selectionRect.height;

      const scaleX = maxWidth / rawWidth;
      const scaleY = maxHeight / rawHeight;
      const computedScale = Math.min(scaleX, scaleY, scaleFactor); // Never go beyond passed scaleFactor

      setAdjustedScale(computedScale); // Save for click mapping

      canvas.width = rawWidth * computedScale;
      canvas.height = rawHeight * computedScale;

      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = false;

      // Calculate crop source from original image
      const imgScaleX = img.naturalWidth / displayedImageWidth;
      const imgScaleY = img.naturalHeight / displayedImageHeight;
      const sx = selectionRect.x * imgScaleX;
      const sy = selectionRect.y * imgScaleY;
      const sw = selectionRect.width * imgScaleX;
      const sh = selectionRect.height * imgScaleY;

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(
        img,
        sx,
        sy,
        sw,
        sh,
        0,
        0,
        rawWidth * computedScale,
        rawHeight * computedScale
      );

      // Draw white dots for existing annotations
      const dotSize = Math.max(3, computedScale);
const dotBorderWidth = 1; // We want a 1px border

clusterMap.forEach(pt => {
  if (
    pt.x >= selectionRect.x &&
    pt.x <= selectionRect.x + selectionRect.width &&
    pt.y >= selectionRect.y &&
    pt.y <= selectionRect.y + selectionRect.height
  ) {
    // Calculate the dot's CENTER coordinates on the canvas
    const dx = Math.round((pt.x - selectionRect.x) * computedScale);
    const dy = Math.round((pt.y - selectionRect.y) * computedScale);

    // Calculate the TOP-LEFT corner for the entire dot (border)
    const borderTopLeftX = dx - dotSize / 2;
    const borderTopLeftY = dy - dotSize / 2;

    // 1. Draw the RED BORDER rectangle first. It has the full `dotSize`.
    ctx.fillStyle = '#FF0000'; // Bright Red
    ctx.fillRect(borderTopLeftX, borderTopLeftY, dotSize, dotSize);

    // 2. Draw the WHITE FILL rectangle on top.
    //    It is smaller and offset to create the border effect.
    const fillSize = dotSize - (dotBorderWidth * 2);
    if (fillSize > 0) { // Only draw the fill if there's space for it
      ctx.fillStyle = 'white';
      ctx.fillRect(
        borderTopLeftX + dotBorderWidth, // Offset from left
        borderTopLeftY + dotBorderWidth, // Offset from top
        fillSize,                        // Smaller width
        fillSize                         // Smaller height
      );
    }
  }
});


      setIsReady(true);
    };
  };

  useEffect(redraw, [
    imageUrl,
    selectionRect,
    scaleFactor,
    displayedImageWidth,
    displayedImageHeight,
    clusterMap
  ]);

  const handleCanvasClick = (e) => {
    if (!isReady) return;
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;

    const origX = selectionRect.x + cx / adjustedScale;
    const origY = selectionRect.y + cy / adjustedScale;

    const existingIndex = clusterMap.findIndex(
      pt => Math.abs(pt.x - origX) < 0.5 && Math.abs(pt.y - origY) < 0.5
    );

    let newMap;
    if (existingIndex >= 0) {
      newMap = clusterMap.filter((_, i) => i !== existingIndex);
    } else {
      newMap = [...clusterMap, { x: origX, y: origY }];
    }
    setClusterMap(newMap);
  };

  const handleSave = async () => {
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
      if (res.ok) alert('Annotations saved!');
      else alert('Save failed');
    } catch (err) {
      console.error(err);
      alert('Error saving');
    }
  };

  if (!imageUrl || !selectionRect) {
    return (
      <div>
        <Header />
        <p>Error: No image or region data provided.</p>
      </div>
    );
  }

  return (
  <div>
    <Header />
    <div className='region-container' style={{ textAlign: 'center', marginTop: '20px' }}>
      <div style={{ marginBottom: '10px' }}>
        <button className='button' onClick={handleSave} style={{ marginRight: '10px' }}>
          Save Annotations
        </button>
        <button className='button' onClick={() => window.history.back()}>
          Go Back to Original Image
        </button>
      </div>
      <canvas
        ref={canvasRef}
        onClick={handleCanvasClick}
        style={{ border: '1px solid #ccc', cursor: 'crosshair' }}
      />
    </div>
  </div>
);
}


export default RegionView;
