import React, { useState, useRef, useEffect } from "react";
import "../styles/Home.css";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { IoSend } from "react-icons/io5";
import Sidebar from "./Sidebar";
import Navbar from "./Navbar";

const Home = () => {
  const [messages, setMessages] = useState([]);
  const chatEndRef = useRef(null);
  const chatBoxRef = useRef(null);
  const textareaRef = useRef(null);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [isOpen, setIsOpen] = useState(false);

  const handleInput = (e) => {
    const textarea = e.target;
    setInput(textarea.value);

    // Reset height to auto to calculate scrollHeight
    textarea.style.height = "auto";

    // Grow only if scrollHeight exceeds current clientHeight
    if (textarea.scrollHeight > textarea.clientHeight) {
      textarea.style.height = textarea.scrollHeight + "px";
    }
  };

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    // Add user message
    setMessages((prev) => [...prev, { text: input, sender: "user" }]);
    const userQuestion = input;
    setInput("");
    setLoading(true);

    if (textareaRef.current) {
      textareaRef.current.style.height = "45px";
    }

    try {
      const res = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: userQuestion }),
      });
      const data = await res.json();

      // Add AI response
      setMessages((prev) => [...prev, { text: data.answer, sender: "bot" }]);
    } catch (err) {
      console.error(err);
      setMessages((prev) => [
        ...prev,
        { text: "Error connecting to backend.", sender: "bot" },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-container">
      <Sidebar isOpen={isOpen} setIsOpen={setIsOpen} />
      <Navbar isOpen={isOpen} />
      {/* Messages */}
      <div className="chat-box" ref={chatBoxRef}>
        {messages.map((msg, index) => (
          <div key={index} className={`message-row ${msg.sender}`}>
            <div className="chat-message">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {msg.text}
              </ReactMarkdown>
            </div>
          </div>
        ))}
        {loading && (
          <div className="message-row bot">
            <div className="chat-message typing-bubble">
              <span></span>
              <span></span>
              <span></span>
            </div>
          </div>
        )}
        <div ref={chatEndRef}></div>
      </div>

      {/* Input */}
      <div className="input-section">
        <div className="input-wrapper">
          <textarea
            ref={textareaRef}
            value={input}
            placeholder="Ask something..."
            onChange={handleInput}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
              }
            }}
          />
          <span
            className={`send-btn ${!input.trim() ? "disabled" : ""}`}
            onClick={input.trim() ? sendMessage : null}
          >
            <IoSend />
          </span>
        </div>
        <div className="footer-text">
          AI can make mistakes. Check important information.
        </div>
      </div>
    </div>
  );
};

export default Home;
