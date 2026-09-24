import React from "react";
import { BrowserRouter as Router, Route, Routes } from "react-router-dom";
import { Helmet, HelmetProvider } from "react-helmet-async";
import ProtectedRoute from "./Common/ProtectedRoute";
import Login from "./Common/Login";
import Signup from "./Common/SignUp";
import HomePage from "./HomePage";
import RidLandingPage from "./ReID/components/LandingPage";
import RidCollage from "./ReID/components/Collage";
import AdminDashboard from "./Common/AdminDashboard";

// Read feature flags
const ENABLE_OBJECT_DETECTION = process.env.REACT_APP_ENABLE_OBJECT_DETECTION === 'true';
const ENABLE_BIRD_COUNT = process.env.REACT_APP_ENABLE_BIRD_COUNT === 'true';

// Conditionally import Object Detection components
let LandingPage, ActiveLearning;
if (ENABLE_OBJECT_DETECTION) {
  LandingPage = require("./ObjectDetection/components/LandingPage").default;
  ActiveLearning = require("./ObjectDetection/components/ActiveLearning").default;
}

// Conditionally import Bird Count components
let Upload, Annotate, Gallery, RegionView, ActiveLearningBirdcount, ActiveLearningBirdcountDetail;
if (ENABLE_BIRD_COUNT) {
  Upload = require("./BirdCount/Upload").default;
  Annotate = require("./BirdCount/Annotate").default;
  Gallery = require("./BirdCount/Gallery").default;
  RegionView = require("./BirdCount/RegionView").default;
  ActiveLearningBirdcount = require("./BirdCount/ActiveLearningBirdcount").default;
  const ActiveLearningModule = require("./BirdCount/ActiveLearningDetail");
  ActiveLearningBirdcountDetail = ActiveLearningModule.ActiveLearningBirdcountDetail;
}

function App() {
  return (
    <HelmetProvider>
      <Router
        future={{
          v7_startTransition: true,
          v7_relativeSplatPath: true,
        }}
      >
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route path="/signup" element={<Signup />} />
          <Route
            path="/*"
            element={
              <ProtectedRoute>
                <Routes>
                  <Route
                    path="/"
                    element={
                      <>
                        <Helmet>
                          <title>Wildlife Monitoring Systems</title>
                        </Helmet>
                        <HomePage />
                      </>
                    }
                  />
                  {ENABLE_OBJECT_DETECTION && (
                    <>
                      <Route
                        path="/species-segregation"
                        element={
                          <>
                            <Helmet>
                              <title>Species Segregation</title>
                            </Helmet>
                            <LandingPage />
                          </>
                        }
                      />
                      <Route
                        path="/active-learning"
                        element={
                          <>
                            <Helmet>
                              <title>Active Learning</title>
                            </Helmet>
                            <ActiveLearning />
                          </>
                        }
                      />
                    </>
                  )}
                  {ENABLE_BIRD_COUNT && (
                    <>
                      <Route path="/upload" element={<Upload />} />
                      <Route path="/annotate" element={<Annotate />} />
                      <Route path="/gallery" element={<Gallery />} />
                      <Route path="/region-view" element={<RegionView/>}/>
                      <Route path="/active-learning-birdcount" element={<ActiveLearningBirdcount/>}/>
                      <Route path="/active-learning-birdcount/detail" element={<ActiveLearningBirdcountDetail/>}/>
                    </>
                  )}
                  <Route
                    path="/re-identification-landing-page"
                    element={<RidLandingPage />}
                  />
                  <Route path="/reid/collage" element={<RidCollage />} />
                  <Route path="/admin" element={<AdminDashboard />} />
                  {/* <Route path="/gallery" element={<Gallery />} /> */}
                </Routes>
              </ProtectedRoute>
            }
          />
        </Routes>
      </Router>
    </HelmetProvider>
  );
}

export default App;
