import axios from "axios";
import { handleUnauthorized } from "../../Common/session";

const API_BASE_URL = process.env.REACT_APP_API_BASE_URL;

const axiosInstance = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
});

// Any 401 outside the auth endpoints themselves means the login is gone: go to /login.
axiosInstance.interceptors.response.use(
  (response) => response,
  (error) => {
    const url = error.config?.url || "";
    if (error.response?.status === 401 && !url.startsWith("/auth/")) handleUnauthorized();
    return Promise.reject(error);
  }
);

export default axiosInstance;
