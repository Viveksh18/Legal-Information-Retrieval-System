import React, { useState } from "react";
import "../styles/ResetPass.css";
import { useNavigate } from "react-router-dom";
import { FaEnvelope } from "react-icons/fa";

const ResetPass = () => {
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");

    if (!email) {
      setError("Please enter your email address.");
      return;
    }

    try {
      setLoading(true);
      const response = await fetch("http://localhost:5000/api/auth/send-otp", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          email: email,
          type: "reset-password",
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        setError(data.message || "Failed to send OTP.");
        return;
      }

      localStorage.setItem("resetEmail", email);

      navigate("/otpauthentication", {
        state: { email, type: "reset-password" },
      });
    } catch (err) {
      setError("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-bg">
      <div className="glass-card4">
        <div className="heading">Forgot Password?</div>
        <div className="subheading">
          Enter your email address and we'll send you an OTP to reset your
          password
        </div>

        <form onSubmit={handleSubmit}>
          <div className="mb-3">
            <label className="form-label">Email address</label>
            <div className="input-wrapper">
              <FaEnvelope className="input-icon" />
              <input
                type="email"
                className="form-control"
                placeholder="Enter your email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>
          </div>

          {error && <p className="error-text">{error}</p>}

          <button type="submit" className="send-otp-btn" disabled={loading}>
            {loading ? "Sending..." : "Send OTP"}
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

export default ResetPass;
