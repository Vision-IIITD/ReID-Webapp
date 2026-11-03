import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { loginUser } from "./api/authApi";
import loginStyles from "./Login.module.css";
import { FaEye, FaEyeSlash } from "react-icons/fa";

const Login = () => {
  const [showPassword, setShowPassword] = useState(false);
  const navigate = useNavigate();

  const [credentials, setCredentials] = useState({
    username: "",
    password: "",
  });
  const [error, setError] = useState("");
  const [notice] = useState(() => {            // e.g. "session expired", set by Common/session.js
    const message = sessionStorage.getItem("authMessage") || "";
    sessionStorage.removeItem("authMessage");
    return message;
  });
  const [loading, setLoading] = useState(false);

  const handleChange = (e) =>
    setCredentials({ ...credentials, [e.target.name]: e.target.value });

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      await loginUser(credentials.username, credentials.password);
      navigate("/");
    } catch (err) {
      if (err.response && err.response.status === 401) {
        setError("Invalid username or password.");
      } else {
        setError("An unexpected error occurred. Please try again.");
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className={loginStyles["login-container"]}>
      <div className={loginStyles["main-content"]}>
        <section className={loginStyles["login-form"]}>
          <h2>Login</h2>
          {notice && <p className={loginStyles["error-text"]}>{notice}</p>}
          <form onSubmit={handleSubmit}>
            <input
              type="text"
              name="username"
              value={credentials.username}
              onChange={handleChange}
              placeholder="Username"
              required
              disabled={loading}
            />
            <div className={loginStyles["password-input-container"]}>
              <input
                type={showPassword ? "text" : "password"}
                name="password"
                value={credentials.password}
                onChange={handleChange}
                placeholder="Password"
                required
                disabled={loading}
                className={loginStyles["password-input"]}
              />
              <span
                className={loginStyles["toggle-password"]}
                onClick={() => setShowPassword((prev) => !prev)}
              >
                {showPassword ? <FaEyeSlash /> : <FaEye />}
              </span>
            </div>

            {error && <p className={loginStyles["error-text"]}>{error}</p>}
            <button
              type="submit"
              className={loginStyles["login-button"]}
              disabled={loading}
            >
              {loading ? "Logging in..." : "Login"}
            </button>
          </form>
          <hr />
          <p className={loginStyles.AuthRedirect}>
            Don't have an account?{" "}
            <span onClick={() => navigate("/signup")}>Sign Up</span>
          </p>
        </section>
      </div>
    </div>
  );
};

export default Login;
