import { Link, useLocation, useNavigate } from "react-router-dom";
import "../styles/auth.css";

const Navbar = () => {
  const location = useLocation();
  const navigate = useNavigate();

  const isLoggedIn = !!localStorage.getItem("token");

  const handleLogOut = () => {
    localStorage.removeItem("token");
    navigate("/login");
  };

  // Show Logout only on Home/About pages
  const showLogout = isLoggedIn && (location.pathname === "/home" || location.pathname === "/about");

  return (
    <nav className="navbar navbar-expand-lg navbar-dark bg-dark">
      <div className="container-fluid">
        <Link className="navbar-brand" to={isLoggedIn ? "/welcome" : "/login"}>
          LeA
        </Link>

        <button
          className="navbar-toggler"
          data-bs-toggle="collapse"
          data-bs-target="#navbarSupportedContent"
        >
          <span className="navbar-toggler-icon"></span>
        </button>

        <div className="collapse navbar-collapse" id="navbarSupportedContent">
          <ul className="navbar-nav me-auto mb-2 mb-lg-0">
            <li className="nav-item">
              {isLoggedIn ? (
                <Link className={`nav-link ${location.pathname === "/home" ? "active" : ""}`} to="/home">
                  Home
                </Link>
              ) : (
                <span className="nav-link disabled">Home</span>
              )}
            </li>

            <li className="nav-item">
              {isLoggedIn ? (
                <Link className={`nav-link ${location.pathname === "/about" ? "active" : ""}`} to="/about">
                  About
                </Link>
              ) : (
                <span className="nav-link disabled">About</span>
              )}
            </li>
          </ul>

          <ul className="navbar-nav ms-auto">
            {showLogout && (
              <li className="nav-item">
                <button className="btn btn-link nav-link" onClick={handleLogOut}>
                  Logout
                </button>
              </li>
            )}

            {!isLoggedIn && (
              <>
                <li className="nav-item">
                  <Link className={`nav-link ${location.pathname === "/login" ? "active" : ""}`} to="/login">
                    Login
                  </Link>
                </li>

                <li className="nav-item">
                  <Link className={`nav-link ${location.pathname === "/signup" ? "active" : ""}`} to="/signup">
                    Signup
                  </Link>
                </li>
              </>
            )}
          </ul>
        </div>
      </div>
    </nav>
  );
};

export default Navbar;