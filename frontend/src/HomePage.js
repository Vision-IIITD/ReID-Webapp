import React, { useCallback, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import styles from './HomePage.module.css';
import Header from './Common/Header';

// Read feature flags
const ENABLE_OBJECT_DETECTION = process.env.REACT_APP_ENABLE_OBJECT_DETECTION === 'true';
const ENABLE_BIRD_COUNT = process.env.REACT_APP_ENABLE_BIRD_COUNT === 'true';
const AUTO_REDIRECT_REID = process.env.REACT_APP_AUTO_REDIRECT_REID === 'true';

const HomePage = () => {
  const navigate = useNavigate();

  const handleRedirect = useCallback(
    (path) => {
      navigate(path);
    },
    [navigate]
  );

  // Auto-redirect to ReID if enabled (for reid_only mode)
  useEffect(() => {
    if (AUTO_REDIRECT_REID) {
      navigate('/re-identification-landing-page');
    }
  }, [navigate]);

  return (
    <>
      <Header />
      <div className={styles.container}>
        <h1 className={styles.title}>Human-in-the-loop Visual Wildlife Monitoring Systems</h1>
        <div className={styles.buttonContainer}>
          {ENABLE_OBJECT_DETECTION && (
            <button
              type="button"
              className={styles.button}
              onClick={() => handleRedirect('/species-segregation')}
            >
              Species Segregation
            </button>
          )}
          {ENABLE_BIRD_COUNT && (
            <button
              type="button"
              className={styles.button}
              onClick={() => handleRedirect('/upload')}
            >
              Bird Count
            </button>
          )}
          <button
            type="button"
            className={styles.button}
            onClick={() => handleRedirect('/re-identification-landing-page')}
          >
            Re-Identification
          </button>
        </div>
      </div>
    </>
  );
};

export default HomePage;