import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { FiPlus, FiMessageSquare, FiMenu, FiSearch, FiSettings, FiLogOut, FiHelpCircle,
  FiInfo 
} from "react-icons/fi";
import "../styles/Sidebar.css";

const Sidebar = (props) => {
  const username = localStorage.getItem("username");
  const useremail = localStorage.getItem("email");
  const [showMenu, setShowMenu] = useState(false);
  const navigate = useNavigate();

  const handleLogout = () => {
    localStorage.removeItem("token");
    localStorage.removeItem("username");
    navigate("/login");
  };

  const handleAbout = () =>{
    navigate("/about");
  };

  return (
    <div>
      {/* Toggle Button */}
      <button
        className="sidebar-toggle"
        onClick={() => props.setIsOpen(!props.isOpen)}
      >
        {props.isOpen ? "" : <FiMenu />}
      </button>

      {/* Overlay */}
      {props.isOpen && (
        <div
          className="sidebar-overlay"
          onClick={() => props.setIsOpen(false)}
        />
      )}

      {/* Sidebar */}
      <div className={`sidebar ${props.isOpen ? "open" : ""}`}>
        {/* Header */}
        <div className="sidebar-header">
          <h2>⚖️ LeA</h2>
        </div>

        {/* New Chat Button */}
        <button className="btn">
          <FiPlus /> New Chat
        </button>

        {/*Chat Search button */}
        <button className="btn">
          <FiSearch /> Search Chats
        </button>

        {/* Chat History */}
        <div className="chat-history">
          <p className="history-label">Your Chats</p>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">What is Article 21?</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">IPC Section 302 punishment</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
          <div className="chat-item">
            <FiMessageSquare className="chat-icon" />
            <span className="chat-title">Bail conditions in India</span>
          </div>
        </div>

        {/* Footer */}
        <div className="sidebar-footer">
          {/* Popup Box */}
          {showMenu && (
            <>
              {/* Click outside to close */}
              <div
                className="menu-backdrop"
                onClick={() => setShowMenu(false)}
              />

              <div className="avatar-menu">
                {/* User Info Header */}
                <div className="avatar-menu-header">
                  <div className="avatar-menu-avatar">
                    {username ? username.charAt(0).toUpperCase() : "U"}
                  </div>
                  <div>
                    <p className="avatar-menu-name">{username}</p>
                    <p className="avatar-menu-email">{useremail}</p>
                  </div>
                </div>

                <hr className="menu-divider" />

                {/* Menu Buttons */}
                <button className="avatar-menu-btn">
                  <FiSettings /> <span>Settings</span>
                </button>

                <button className="avatar-menu-btn">
                  <FiHelpCircle /> <span>Help & FAQ</span>
                </button>
                <button className="avatar-menu-btn" onClick={handleAbout}>
                  <FiInfo /> <span>About us</span>
                </button>

                <hr className="menu-divider" />

                <button
                  className="avatar-menu-btn logout"
                  onClick={handleLogout}
                >
                  <FiLogOut /> <span>Log Out</span>
                </button>
              </div>
            </>
          )}

          {/* Avatar Row */}
          <div className="user-profile" onClick={() => setShowMenu(!showMenu)}>
            <div className="user-avatar">
              {username ? username.charAt(0).toUpperCase() : "U"}
            </div>
            <p className="user-name">{username}</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Sidebar;
