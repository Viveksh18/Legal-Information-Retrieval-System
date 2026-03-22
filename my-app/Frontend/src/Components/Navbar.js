import "../styles/Navbar.css";

const Navbar = (props) => {
  return (
    <nav className="navbar navbar-expand-lg navbar-glass">
      <div className="container-fluid">
        <span
          className={`navbar-brand ${props.isOpen ? "hide-on-mobile" : ""}`}
          style={{
            transition: "margin 0.001s ease",
            marginLeft: props.isOpen ? "270px" : "30px",
          }}
        >
          <h4>⚖️ LeA</h4>
        </span>

        <div className="collapse navbar-collapse" id="navbarSupportedContent">
          {/*s <ul className="navbar-nav me-auto mb-2 mb-lg-0">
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
          </ul> */}

          {/*<ul className="navbar-nav ms-auto">
            {showLogout && (
              <li className="nav-item">
                <button
                  className="btn btn-link nav-link"
                  onClick={handleLogOut}
                >
                  Logout
                </button>
              </li>
            )}

            {!isLoggedIn && (
              <>
                <li className="nav-item">
                  <Link
                    className={`nav-link ${location.pathname === "/login" ? "active" : ""}`}
                    to="/login"
                  >
                    Login
                  </Link>
                </li>

                <li className="nav-item">
                  <Link
                    className={`nav-link ${location.pathname === "/signup" ? "active" : ""}`}
                    to="/signup"
                  >
                    Signup
                  </Link>
                </li>
              </>
            )}
          </ul>*/}
        </div>
      </div>
    </nav>
  );
};

export default Navbar;


