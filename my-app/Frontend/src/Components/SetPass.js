import React, { useState } from "react";
import "../styles/SetPass.css";
import { FaLock } from "react-icons/fa";
import { useNavigate, useLocation } from "react-router-dom";

const SetPass = (props) => {
  const navigate = useNavigate();
  const { email: stateEmail } = useLocation().state || {};
  const email = stateEmail || localStorage.getItem("resetEmail");
  console.log("email from state:", email);
  const [password, setPassword] = useState("");
  const [cpassword, setCpassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");

    if (!password || !cpassword) {
      setError("Please fill in all fields.");
      return;
    }

    if (password !== cpassword) {
      setError("Passwords do not match.");
      return;
    }

    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }

    try {
      setLoading(true);

      const response = await fetch(
        "http://localhost:5000/api/auth/reset-password",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, newPassword: password }),
        },
      );

      const data = await response.json();

      if (!response.ok) {
        setError(data.message || "Failed to reset password.");
        return;
      }

      props.showAlert("Password reset successfully!", "success");
      localStorage.removeItem("resetEmail");
      navigate("/login");
    } catch (err) {
      setError("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-bg">
      <div className="glass-card5">
        <div className="heading">Reset your password</div>
        <div className="subheading">
          Enter your new password below to reset your account
        </div>

        <form onSubmit={handleSubmit}>
          <div className="mb-3">
            <label className="form-label">New Password</label>
            <div className="input-wrapper">
              <FaLock className="input-icon" />
              <input
                type="password"
                className="form-control"
                placeholder="Enter your new password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>
          </div>

          <div className="mb-3">
            <label className="form-label">Confirm Password</label>
            <div className="input-wrapper">
              <FaLock className="input-icon" />
              <input
                type="password"
                className="form-control"
                placeholder="Confirm your new password"
                value={cpassword}
                onChange={(e) => setCpassword(e.target.value)}
              />
            </div>
          </div>

          {error && <p className="error-text">{error}</p>}

          <button type="submit" className="reset-btn" disabled={loading}>
            {loading ? "Resetting..." : "Reset Password"}
          </button>
        </form>

        <p className="small">
          Remembered your password?{" "}
          <span className="link" onClick={() => navigate("/login")}>
            Back to login
          </span>
        </p>
      </div>
    </div>
  );
};

export default SetPass;
