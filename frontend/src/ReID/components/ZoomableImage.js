import React, { useState, useRef, useEffect, useCallback } from 'react';

// Zoom + pan for one photo in the compare dialog. The <img> is the full original, drawn to fit the
// box at 1x; zooming only changes a CSS transform, so nothing new is fetched. Each instance is
// independent: the two photos in the dialog are never aligned, so a shared zoom would not help.
//
// `focus` (optional) is the detector's box {x, y, width, height} in the photo's own pixels. When
// given, the photo opens zoomed on that box, padded like the saved crop; "Full" shows the whole
// frame and "Crop" returns to the box.
const MIN_ZOOM = 1;
const MAX_ZOOM = 16;
const BUTTON_STEP = 1.25;
const WHEEL_STEP = 1.1;
const FOCUS_PADDING = 0.1;   // same 10% the crop files carry

const FIT = { scale: 1, tx: 0, ty: 0 };
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

const ZoomableImage = ({ src, alt, onError, focus = null }) => {
  const [view, setView] = useState(FIT);          // transform-origin is 0 0
  const [dragging, setDragging] = useState(false);
  const viewportRef = useRef(null);
  const imgRef = useRef(null);
  const dragRef = useRef(null);                   // {startX, startY, tx, ty} while a drag is active

  // View that fills the box with the focus rectangle; FIT when there is no usable focus.
  const focusView = useCallback(() => {
    const box = viewportRef.current, img = imgRef.current;
    if (!focus || !box || !img || !img.naturalWidth || !focus.width || !focus.height) return FIT;
    const W = box.clientWidth, H = box.clientHeight;
    const r = Math.min(W / img.naturalWidth, H / img.naturalHeight);   // contain ratio at 1x
    const ox = (W - img.naturalWidth * r) / 2, oy = (H - img.naturalHeight * r) / 2;
    const fx = ox + (focus.x - focus.width * FOCUS_PADDING) * r;
    const fy = oy + (focus.y - focus.height * FOCUS_PADDING) * r;
    const fw = focus.width * (1 + 2 * FOCUS_PADDING) * r;
    const fh = focus.height * (1 + 2 * FOCUS_PADDING) * r;
    const scale = clamp(Math.min(W / fw, H / fh), MIN_ZOOM, MAX_ZOOM);
    if (scale === 1) return FIT;
    return {
      scale,
      tx: clamp(W / 2 - (fx + fw / 2) * scale, W - W * scale, 0),
      ty: clamp(H / 2 - (fy + fh / 2) * scale, H - H * scale, 0),
    };
  }, [focus]);

  const showFocus = useCallback(() => setView(focusView()), [focusView]);

  // New photo: start on its crop once the pixels are known (onLoad), or at once if already cached.
  useEffect(() => {
    setView(FIT);
    const img = imgRef.current;
    if (img && img.complete && img.naturalWidth) showFocus();
  }, [src, showFocus]);

  // Scale by `factor` keeping the viewport point (cx, cy) fixed, then keep the image inside the box.
  const zoomAt = useCallback((factor, cx, cy) => {
    const box = viewportRef.current;
    if (!box) return;
    const W = box.clientWidth, H = box.clientHeight;
    setView(prev => {
      const scale = clamp(prev.scale * factor, MIN_ZOOM, MAX_ZOOM);
      if (scale === 1) return FIT;
      const ratio = scale / prev.scale;
      return {
        scale,
        tx: clamp(cx - (cx - prev.tx) * ratio, W - W * scale, 0),
        ty: clamp(cy - (cy - prev.ty) * ratio, H - H * scale, 0),
      };
    });
  }, []);

  // React's onWheel is passive and cannot stop the dialog from scrolling, so listen natively.
  useEffect(() => {
    const box = viewportRef.current;
    if (!box) return undefined;
    const onWheel = (e) => {
      e.preventDefault();
      const r = box.getBoundingClientRect();
      zoomAt(e.deltaY < 0 ? WHEEL_STEP : 1 / WHEEL_STEP, e.clientX - r.left, e.clientY - r.top);
    };
    box.addEventListener('wheel', onWheel, { passive: false });
    return () => box.removeEventListener('wheel', onWheel);
  }, [zoomAt]);

  const onMouseDown = (e) => {
    if (view.scale === 1 || e.button !== 0) return;
    e.preventDefault();
    const box = viewportRef.current;
    const W = box.clientWidth, H = box.clientHeight;
    dragRef.current = { startX: e.clientX, startY: e.clientY, tx: view.tx, ty: view.ty };
    const onMove = (ev) => {
      const d = dragRef.current;
      if (!d) return;
      setView(prev => ({
        scale: prev.scale,
        tx: clamp(d.tx + ev.clientX - d.startX, W - W * prev.scale, 0),
        ty: clamp(d.ty + ev.clientY - d.startY, H - H * prev.scale, 0),
      }));
    };
    const onUp = () => {
      dragRef.current = null;
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      setDragging(false);
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    setDragging(true);
  };

  const zoomCentre = (factor) => {
    const box = viewportRef.current;
    if (box) zoomAt(factor, box.clientWidth / 2, box.clientHeight / 2);
  };

  const cursor = view.scale === 1 ? 'default' : (dragging ? 'grabbing' : 'grab');

  return (
    <div className="zoom-viewport" ref={viewportRef} onMouseDown={onMouseDown} style={{ cursor }}>
      <img
        ref={imgRef}
        src={src}
        alt={alt}
        onError={onError}
        onLoad={showFocus}
        draggable={false}
        style={{ transform: `translate(${view.tx}px, ${view.ty}px) scale(${view.scale})` }}
      />
      <div className="zoom-controls" onMouseDown={(e) => e.stopPropagation()}>
        <button type="button" onClick={() => zoomCentre(1 / BUTTON_STEP)} title="Zoom out">−</button>
        <span>{view.scale.toFixed(1)}×</span>
        <button type="button" onClick={() => zoomCentre(BUTTON_STEP)} title="Zoom in">+</button>
        {focus && <button type="button" onClick={showFocus} title="Zoom to the detected animal">Crop</button>}
        <button type="button" onClick={() => setView(FIT)} title="Show the whole photo">Full</button>
      </div>
    </div>
  );
};

export default ZoomableImage;
