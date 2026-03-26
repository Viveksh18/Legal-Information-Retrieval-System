import React, { useState } from "react";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import Login from "./Components/Login";
import Home from "./Components/Home";
import Signup from "./Components/Signup";
import Alert from "./Components/Alert";
import Navbar from "./Components/Navbar";
import Welcome from "./Components/Welcome";
import About from "./Components/About";
import ProtectedRoute from "./Components/ProtectedRoute";
import OtpPage from "./Components/OTPAuth";
import ResetPass from "./Components/ResetPass";
import SetPass from "./Components/SetPass";

function App() {
  const [alert, setAlert] = useState(null);
  const [isLoggedIn, setIsLoggedIn] = useState(!!localStorage.getItem("token")); 

  const showAlert = (message, type) => {
    setAlert({ msg: message, type });
    setTimeout(() => setAlert(null), 2000);
  };

  const handleLogin = () => {
    localStorage.setItem("token", "your-token");
    setIsLoggedIn(true); 
  };

  const handleLogout = () => {
    localStorage.removeItem("token");
    setIsLoggedIn(false); 
  };

  return (
    <BrowserRouter>
      <>
        <Navbar isLoggedIn={isLoggedIn} handleLogout={handleLogout} />
        <Alert alert={alert} />
        <Routes>
          <Route path="/" element={isLoggedIn ? <Navigate to="/welcome" /> : <Navigate to="/login" />} />

          {/* Public routes */}
          <Route path="/login" element={isLoggedIn ? <Navigate to="/welcome" /> : <Login showAlert={showAlert} handleLogin={handleLogin} />} />
          <Route path="/signup" element={isLoggedIn ? <Navigate to="/otpauthentication" /> : <Signup showAlert={showAlert} />} />
          <Route path="/otpauthentication" element={isLoggedIn ? <Navigate to="/welcome" /> : <OtpPage showAlert={showAlert} />}/>
          <Route path="/resetpassword" element={<ResetPass showAlert={showAlert} />} /> 
          <Route path="/setpassword" element={<SetPass showAlert={showAlert} />} />     

          {/* Protected routes */}
          <Route path="/welcome" element={<ProtectedRoute isLoggedIn={isLoggedIn}><Welcome /></ProtectedRoute>} />
          <Route path="/home" element={<ProtectedRoute isLoggedIn={isLoggedIn}><Home /></ProtectedRoute>} />
          <Route path="/about" element={<ProtectedRoute isLoggedIn={isLoggedIn}><About /></ProtectedRoute>} />
        </Routes>
      </>
    </BrowserRouter>
  );
}

export default App;