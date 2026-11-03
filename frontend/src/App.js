import React from "react";
import { BrowserRouter as Router, Route, Routes } from "react-router-dom";
import { Helmet, HelmetProvider } from "react-helmet-async";
import ProtectedRoute from "./Common/ProtectedRoute";
import Login from "./Common/Login";
import Signup from "./Common/SignUp";
import RidLandingPage from "./ReID/components/LandingPage";
import RidCollage from "./ReID/components/Collage";
import AdminDashboard from "./Common/AdminDashboard";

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
                          <title>Wildlife Re-Identification</title>
                        </Helmet>
                        <RidLandingPage />
                      </>
                    }
                  />
                  <Route path="/reid/collage" element={<RidCollage />} />
                  <Route path="/admin" element={<AdminDashboard />} />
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
