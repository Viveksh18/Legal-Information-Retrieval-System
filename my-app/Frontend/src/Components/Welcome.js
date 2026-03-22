import React from "react";
import { useNavigate } from "react-router-dom";
import "../styles/Welcome.css";
import { FaBalanceScale, FaGavel, FaBook } from "react-icons/fa";

const Welcome = () =>{
  const navigate = useNavigate();

  return (
    <div className="auth-bg">
      <div className="glass-card0">
        
        <h1 className="heading">Legal Assistant</h1>
        <p className="subtext">
          Smart legal help powered by AI
        </p>

        <div className="features">
          <div className="feature">
            <FaBalanceScale className="icon" />
            <p>Legal Guidance</p>
          </div>

          <div className="feature">
            <FaGavel className="icon" />
            <p>Case Insights</p>
          </div>

          <div className="feature">
            <FaBook className="icon" />
            <p>Law Knowledge</p>
          </div>
        </div>

        <button
          className="welcome-btn"
          onClick={() => navigate("/home")}
        >
          Get Started
        </button>

      </div>
    </div>
  );
}

export default Welcome;