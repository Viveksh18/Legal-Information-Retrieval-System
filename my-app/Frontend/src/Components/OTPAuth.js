import React, { useRef, useState, useEffect } from "react";
import "../styles/OTPAuth.css";
import { useNavigate, useLocation } from "react-router-dom";
import { HiShieldCheck } from "react-icons/hi";

const OTPAuth = (props) => {
  const navigate = useNavigate();
  const location = useLocation();

  const {
    email,
    type,
    name: userName,
    password: userPassword,
  } = location.state || {};
  const useremail = email || localStorage.getItem("email");

  const inputRefs = useRef([]);

  const [timer, setTimer] = useState(60);
  const [attempts, setAttempts] = useState(3);
  const [isTimerRunning, setIsTimerRunning] = useState(true);
  const [blocked, setBlocked] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [sendingOtp, setSendingOtp] = useState(false);
  const [resendTrigger, setResendTrigger] = useState(0);
  const [resendCount, setResendCount] = useState(0);
  const MAX_RESEND = 3;

  const clearInputs = () => {
    inputRefs.current.forEach((el) => {
      if (el) el.value = "";
    });
    inputRefs.current[0]?.focus();
  };

  const getOTP = () => {
    return inputRefs.current.map((el) => el?.value || "").join("");
  };

  useEffect(() => {
    setTimer(60);
    setIsTimerRunning(true);

    const interval = setInterval(() => {
      setTimer((prev) => {
        if (prev <= 1) {
          clearInterval(interval);
          setIsTimerRunning(false);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);

    return () => clearInterval(interval);
  }, [resendTrigger]);

  const handleVerify = async () => {
    const otp = getOTP();
    setError("");

    if (!useremail || !type) {
      setError("Email or request type is missing.");
      return;
    }

    if (otp.length < 6) {
      setError("Please enter all 6 digits.");
      return;
    }

    setLoading(true);

    try {
      const res = await fetch("http://localhost:5000/api/auth/verify-otp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: useremail, otp, type }),
      });

      const data = await res.json();

      if (res.ok && data.success) {
        if (data.authToken) {
          localStorage.setItem("token", data.authToken);
        }
        clearInputs();

        // ✅ Navigate based on type
        if (type === "reset-password") {
          navigate("/setpassword", { state: { email: useremail } });
        } else {
          navigate("/welcome");
          props.showAlert("Account Created Successfully", "success");
        }
      } else {
        const newAttempts = attempts - 1;
        setAttempts(newAttempts);
        setError(data.message || "Invalid OTP.");
        clearInputs();

        if (newAttempts <= 0) {
          setBlocked(true);
        }
      }
    } catch (err) {
      setError("Verification failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleResend = async () => {
    if (timer > 0 || blocked || sendingOtp) return;

    if (resendCount >= MAX_RESEND) {
      setBlocked(true);
      setError("Maximum resend attempts reached. Please try again later.");
      return;
    }

    setError("");
    setSendingOtp(true);

    try {
      const res = await fetch("http://localhost:5000/api/auth/send-otp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: useremail,
          type,
          name: userName,
          password: userPassword,
        }),
      });

      const data = await res.json();

      if (res.ok && data.success) {
        clearInputs();
        setResendCount((prev) => prev + 1);
        setResendTrigger((prev) => prev + 1);
      } else {
        setError(data.message || "Failed to resend OTP.");
      }
    } catch (err) {
      setError("Resend failed.");
    } finally {
      setSendingOtp(false);
    }
  };

  const handleChange = (e, index) => {
    const value = e.target.value;

    if (!/^\d$/.test(value)) {
      e.target.value = "";
      return;
    }

    if (value && index < inputRefs.current.length - 1) {
      inputRefs.current[index + 1].focus();
    }
  };

  const handleKeyDown = (e, index) => {
    if (e.key === "Backspace") {
      if (e.target.value === "" && index > 0) {
        inputRefs.current[index - 1].focus();
        inputRefs.current[index - 1].value = "";
      } else {
        e.target.value = "";
      }
    }
  };

  const handlePaste = (e) => {
    e.preventDefault();
    const pasted = e.clipboardData
      .getData("text")
      .replace(/\D/g, "")
      .slice(0, 6);

    pasted.split("").forEach((char, i) => {
      if (inputRefs.current[i]) {
        inputRefs.current[i].value = char;
      }
    });

    const nextIndex = pasted.length < 6 ? pasted.length : 5;
    inputRefs.current[nextIndex]?.focus();
  };

  return (
    <div className="auth-bg">
      <div className="glass-card">
        <HiShieldCheck className="shield-icon" />
        <h6 className="heading">EMAIL VERIFICATION</h6>
        <div className="subheading">Enter the verification code</div>
        <div className="text">We have sent a 6-digit code to your email.</div>
        <div className="email">{useremail}</div>

        <div className="form-otp">
          {[0, 1, 2, 3, 4, 5].map((index) => (
            <input
              key={index}
              ref={(el) => (inputRefs.current[index] = el)}
              className="form-otp-control"
              type="text"
              inputMode="numeric"
              maxLength={1}
              onChange={(e) => handleChange(e, index)}
              onKeyDown={(e) => handleKeyDown(e, index)}
              onPaste={handlePaste}
              disabled={blocked || sendingOtp}
            />
          ))}
        </div>

        {error && <div className="error-text">{error}</div>}

        {/* Show wrong OTP attempts remaining */}
        {!blocked && attempts < 3 && (
          <div className="attempts-text">
            {attempts} attempt{attempts !== 1 ? "s" : ""} remaining
          </div>
        )}

        {/* Show resend attempts remaining */}
        {!blocked && resendCount > 0 && resendCount < MAX_RESEND && (
          <div className="attempts-text">
            {MAX_RESEND - resendCount} resend attempt
            {MAX_RESEND - resendCount !== 1 ? "s" : ""} remaining
          </div>
        )}

        {blocked && (
          <div className="blocked-text">
            Maximum attempts reached. Please try again later.
          </div>
        )}

        <div className="btn-group">
          <button
            className="welcome-btn"
            onClick={handleVerify}
            disabled={blocked || loading || sendingOtp}
          >
            {loading ? "Verifying..." : "Verify Email"}
          </button>

          <div className="resend-wrapper">
            {sendingOtp ? (
              <span className="timer-text">Sending OTP...</span>
            ) : timer > 0 ? (
              <span className="timer-text">
                Resend code in <strong>{timer}s</strong>
              </span>
            ) : (
              <button
                className="link-btn"
                onClick={handleResend}
                disabled={blocked}
              >
                Resend code
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default OTPAuth;
