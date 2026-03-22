import React, { useEffect, useRef, useState } from "react";
import "../styles/About.css";
import { useNavigate } from "react-router-dom";
import { FaBalanceScale, FaBrain, FaSearch, FaShieldAlt, FaBackward } from "react-icons/fa";

const About = () => {
  const sectionsRef = useRef([]);
  const navigate = useNavigate();

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          entry.target.classList.toggle("show", entry.isIntersecting);
        });
      },
      { threshold: 0.1 },
    );

    sectionsRef.current.forEach((el) => {
      if (el) {
        observer.observe(el);
        el.classList.add("show");
      }
    });

    return () => observer.disconnect();
  }, []);

  const addToRefs = (el) => {
    if (el && !sectionsRef.current.includes(el)) {
      sectionsRef.current.push(el);
    }
  };

  const handleLogin = () =>{
    navigate("/home");
  };

  return (
    <div className="about-container">
      <div className="about-card">
        <h1 className="about-title">About Our Legal AI</h1>

        {/* Intro */}
        <section ref={addToRefs} className="fade-section">
          <p className="about-text">
            Our platform is powered by an advanced Retrieval-Augmented
            Generation (RAG) architecture, enhanced with a Corrective Retrieval
            (CRAG) layer to ensure reliability even in complex legal queries.
          </p>
        </section>

        {/* How It Works */}
        <section ref={addToRefs} className="fade-section">
          <h2 className="section-title">How It Works</h2>

          <div className="about-text">
            <strong>
              <FaBalanceScale /> 1. Primary Legal Retrieval
            </strong>
            <p>
              Our system first searches a curated database of trusted legal
              documents, including statutes, case law, and regulatory materials.
              This ensures responses are grounded in authoritative sources.
            </p>
          </div>

          <div className="about-text">
            <strong>
              <FaBrain /> 2. Relevance Evaluation (CRAG)
            </strong>
            <p>
              We evaluate whether the retrieved information is sufficient and
              relevant. If confidence is low, the system avoids generating
              inaccurate answers.
            </p>
          </div>

          <div className="about-text">
            <strong>
              <FaSearch /> 3. Web Augmentation (Tavily)
            </strong>
            <p>
              When internal sources are insufficient, the system uses tools like
              Tavily to fetch up-to-date external legal information.
            </p>
          </div>

          <div className="about-text">
            <strong>
              <FaShieldAlt /> 4. Response Generation
            </strong>
            <p>
              The model combines internal and external data to produce accurate,
              context-aware responses.
            </p>
          </div>
        </section>

        <section ref={addToRefs} className="fade-section">
          <h2 className="section-title">System Flow</h2>
          <div className="flow-premium">
            <div className="flow-node">
              🧾<span>Query</span>
            </div>
            <div className="flow-line"></div>

            <div className="flow-node">
              📚<span>Vector DB (RAG)</span>
            </div>
            <div className="flow-line"></div>

            <div className="flow-node">
              🧠<span>CRAG Evaluator</span>
            </div>
            <div className="flow-line"></div>

            <div className="flow-node">
              🌐<span>Tavily Search</span>
            </div>
            <div className="flow-line"></div>

            <div className="flow-node success">
              ✅<span>Final Answer</span>
            </div>
          </div>
        </section>

        {/* Commitment */}
        <section ref={addToRefs} className="fade-section">
          <h2 className="section-title">Our Commitment</h2>
          <ul className="about-list">
            <li>Curated legal knowledge bases</li>
            <li>Real-time information retrieval</li>
            <li>Transparent and explainable outputs</li>
          </ul>
        </section>

        {/* Disclaimer */}
        <section ref={addToRefs} className="fade-section">
          <h2 className="section-title">Disclaimer</h2>
          <p className="about-text">
            This platform is intended for informational purposes only and does
            not constitute legal advice. Always consult a qualified legal
            professional for specific legal concerns.
          </p>
        </section>

        {/*button for back home page */}
        <div style={{ textAlign: "center", marginTop: "30px" }}>
          <button className="about-btn" style={{ width: "fit-content", padding: "10px 30px" }} onClick={handleLogin}>
           <FaBackward/> Back to chat
          </button>
        </div>

        {/* Footer */}
        <footer className="about-footer">
          <p>© 2026 CRAG Legal Assistant</p>
          <p>Built by Vivek Sharma • Powered by RAG + CRAG Architecture</p>
        </footer>
      </div>
    </div>
  );
};

export default About;
