import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import "../styles/Signup.css";
import { FaUser, FaLock, FaEnvelope } from "react-icons/fa";

const Signup = (props) => {
  const [credential, setCredential] = useState({
    name: "",
    email: "",
    password: "",
    cpassword: "",
  });

  const navigate = useNavigate();

  const handlesubmit = async (e) => {
    e.preventDefault();

    if (credential.password !== credential.cpassword) {
      props.showAlert("Passwords do not match", "danger");
      return;
    }

    const response = await fetch("http://localhost:5000/api/auth/createuser", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        name: credential.name,
        email: credential.email,
        password: credential.password,
      }),
    });

    const json = await response.json();

    if (json.success) {
      localStorage.setItem("token", json.authToken);
      localStorage.setItem("username", credential.name);
      localStorage.setItem("email",credential.email)
      navigate("/welcome");
      props.showAlert("Account Created Successfully", "success");
    } else {
      props.showAlert("User already exists or invalid data", "danger");
    }
  };

  const onchange = (e) => {
    setCredential({
      ...credential,
      [e.target.name]: e.target.value,
    });
  };

  return (
    <div className="auth-bg">
      <form className="glass-card1" onSubmit={handlesubmit}>
        <h2 className="title">Sign Up</h2>

        {/* Row 1 */}
        <div className="input-row">
          <div className="input-field">
            <label>Full Name</label>
            <div className="input-group">
              <FaUser className="input-icon" />
              <input
                type="text"
                name="name"
                placeholder="Enter your name"
                className="input"
                value={credential.name}
                onChange={onchange}
                required
              />
            </div>
          </div>

          <div className="input-field">
            <label>Email Address</label>
            <div className="input-group">
              <FaEnvelope className="input-icon" />
              <input
                type="email"
                name="email"
                placeholder="Enter your email"
                className="input"
                value={credential.email}
                onChange={onchange}
                required
              />
            </div>
          </div>
        </div>

        {/* Row 2 */}
        <div className="input-row">
          <div className="input-field">
            <label>Password</label>
            <div className="input-group">
              <FaLock className="input-icon" />
              <input
                type="password"
                name="password"
                placeholder="Enter password"
                className="input"
                value={credential.password}
                onChange={onchange}
                required
              />
            </div>
          </div>

          <div className="input-field">
            <label>Confirm Password</label>
            <div className="input-group">
              <FaLock className="input-icon" />
              <input
                type="password"
                name="cpassword"
                placeholder="Re-enter password"
                className="input"
                value={credential.cpassword}
                onChange={onchange}
                required
              />
            </div>
          </div>
        </div>

        {/* Terms */}
        <div className="terms">
          <label>
            <input type="checkbox" required />
            <span>
              I agree to the <span className="link">Terms</span> and{" "}
              <span className="link">Privacy Policy</span>
            </span>
          </label>
        </div>

        {/* Button */}
        <button type="submit" className="signup-btn">
          Create Account
        </button>

        {/* Login */}
        <p className="small">
          Already have an account?{" "}
          <span className="link" onClick={() => navigate("/login")}>
            Login
          </span>
        </p>
      </form>
    </div>
  );
};

export default Signup;
