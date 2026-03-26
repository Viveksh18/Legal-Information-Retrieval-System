import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { FaLock, FaEnvelope } from "react-icons/fa";
import "../styles/Login.css";

const Login = (props) => {
  const navigate = useNavigate();

  const [credential, setCredential] = useState({
    email: "",
    password: "",
  });

  const handlesubmit = async (e) => {
    e.preventDefault();

    const response = await fetch("http://localhost:5000/api/auth/login", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(credential),
    });

    const json = await response.json();

    if (json.success) {
      localStorage.setItem("token", json.authToken);
      const userRes = await fetch("http://localhost:5000/api/auth/getuser",{
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "auth-token": json.authToken,
        },
      });
      const userData = await userRes.json();

      localStorage.setItem("username", userData.name);
      localStorage.setItem("email", credential.email);
      navigate("/welcome");
      props.showAlert("Logged in Successfully", "success");
    } else {
      props.showAlert("Invalid Credentials", "danger");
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
      <form className="glass-card2" onSubmit={handlesubmit}>
        <h2 className="title">Login</h2>

        <div className="input-field">
          <label>Email</label>
          <div className="input-group">
            <FaEnvelope className="input-icon" />
            <input
              type="email"
              name="email"
              placeholder="Enter your email"
              value={credential.email}
              onChange={onchange}
              className="input"
            />
          </div>
        </div>

        <div className="input-field">
          <label>Password</label>
          <div className="input-group">
            <FaLock className="input-icon" />
            <input
              type="password"
              name="password"
              placeholder="Enter your password"
              value={credential.password}
              onChange={onchange}
              className="input"
            />
          </div>
        </div>
        <div className="row">
          <label className="remember">
            <input type="checkbox" />
            <span>Remember me</span>
          </label>

          <span className="forgot"onClick={() => navigate("/resetpassword")}>Forgot Password?</span>
        </div>

        {/* Button */}
        <button type="submit" className="login-btn">
          Login
        </button>

        {/* Signup */}
        <p className="small">
          Don’t have an account?{" "}
          <span className="link" onClick={() => navigate("/signup")}>
            Sign up
          </span>
        </p>
      </form>
    </div>
  );
};

export default Login;
