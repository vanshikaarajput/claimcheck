import { useState } from "react";
import {
  Search,
  ShieldCheck,
  ShieldAlert,
  ShieldQuestion,
  ExternalLink,
  Loader2,
  FileText,
  Sparkles,
} from "lucide-react";
import "./App.css";

type Evidence = {
  source: string;
  title: string;
  url: string;
  content: string;
  published_date?: string | null;
};

type ClaimResponse = {
  claim: string;
  evidence: Evidence[];
  verdict: string;
  confidence: number;
  reasoning: string;
  supporting_sources: string[];
};

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function App() {
  const [claim, setClaim] = useState("");
  const [result, setResult] = useState<ClaimResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const verifyClaim = async () => {
    const trimmedClaim = claim.trim();

    if (!trimmedClaim) {
      setError("Please enter a claim to verify.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/verify`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          claim: trimmedClaim,
        }),
      });

      if (!response.ok) {
        throw new Error(`Backend returned ${response.status}`);
      }

      const data: ClaimResponse = await response.json();

      setResult(data);
    } catch (err) {
      console.error(err);

      setError(
        "Unable to connect to ClaimCheck backend. Make sure the FastAPI server is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (
    event: React.KeyboardEvent<HTMLTextAreaElement>
  ) => {
    if (event.key === "Enter" && event.ctrlKey) {
      verifyClaim();
    }
  };

  const getVerdictClass = () => {
    if (!result) return "";

    if (result.verdict === "VERIFIED") {
      return "verified";
    }

    if (result.verdict === "CONTRADICTED") {
      return "contradicted";
    }

    return "insufficient";
  };

  const getVerdictIcon = () => {
    if (!result) return null;

    if (result.verdict === "VERIFIED") {
      return <ShieldCheck size={30} />;
    }

    if (result.verdict === "CONTRADICTED") {
      return <ShieldAlert size={30} />;
    }

    return <ShieldQuestion size={30} />;
  };

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <div className="brand-icon">
            <ShieldCheck size={24} />
          </div>

          <div>
            <h1>ClaimCheck</h1>
            <span>Evidence-Based Fact Checking</span>
          </div>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          Local AI Engine
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <div className="hero-badge">
            <Sparkles size={16} />
            AI-Assisted Verification
          </div>

          <h2>
            Verify claims using
            <span> evidence, not guesses.</span>
          </h2>

          <p>
            Enter a factual claim and ClaimCheck retrieves evidence from
            multiple sources, evaluates the evidence, and produces a
            structured verdict.
          </p>
        </section>

        <section className="claim-card">
          <div className="section-label">
            <FileText size={18} />
            Enter a claim
          </div>

          <textarea
            value={claim}
            onChange={(event) => setClaim(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder='Example: "Water boils at 100 degrees Celsius at sea level."'
            disabled={loading}
          />

          <div className="input-footer">
            <span>Press Ctrl + Enter to verify</span>

            <button
              className="verify-button"
              onClick={verifyClaim}
              disabled={loading}
            >
              {loading ? (
                <>
                  <Loader2 className="spin" size={18} />
                  Analyzing...
                </>
              ) : (
                <>
                  <Search size={18} />
                  Verify Claim
                </>
              )}
            </button>
          </div>
        </section>

        {error && (
          <div className="error-box">
            <ShieldAlert size={20} />
            <span>{error}</span>
          </div>
        )}

        {loading && (
          <section className="loading-card">
            <div className="loading-spinner">
              <Loader2 className="spin" size={32} />
            </div>

            <h3>Analyzing claim...</h3>

            <p>
              Retrieving evidence and evaluating the available sources.
            </p>
          </section>
        )}

        {result && !loading && (
          <section className="results">
            <div className="result-header">
              <div>
                <div className="section-label">
                  <ShieldCheck size={18} />
                  Verification Result
                </div>

                <h3>Claim Analysis</h3>
              </div>
            </div>

            <div className="claim-display">
              <span>CLAIM</span>
              <p>{result.claim}</p>
            </div>

            <div className="verdict-grid">
              <div className={`verdict-card ${getVerdictClass()}`}>
                <div className="verdict-icon">
                  {getVerdictIcon()}
                </div>

                <div>
                  <span className="card-label">FINAL VERDICT</span>
                  <h2>{result.verdict}</h2>
                </div>
              </div>

              <div className="confidence-card">
                <span className="card-label">CONFIDENCE</span>

                <div className="confidence-value">
                  {result.confidence}%
                </div>

                <div className="confidence-bar">
                  <div
                    className="confidence-fill"
                    style={{
                      width: `${Math.max(
                        0,
                        Math.min(100, result.confidence)
                      )}%`,
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="reasoning-card">
              <div className="section-label">
                <Sparkles size={18} />
                AI Reasoning
              </div>

              <p>{result.reasoning}</p>
            </div>

            {result.supporting_sources.length > 0 && (
              <div className="sources-card">
                <div className="section-label">
                  <ShieldCheck size={18} />
                  Supporting Sources
                </div>

                <div className="source-list">
                  {result.supporting_sources.map((source, index) => (
                    <div
                      className="supporting-source"
                      key={`${source}-${index}`}
                    >
                      <span className="source-number">
                        {index + 1}
                      </span>

                      <span>{source}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="evidence-section">
              <div className="evidence-heading">
                <div>
                  <div className="section-label">
                    <FileText size={18} />
                    Retrieved Evidence
                  </div>

                  <h3>{result.evidence.length} evidence items</h3>
                </div>
              </div>

              <div className="evidence-grid">
                {result.evidence.map((item, index) => (
                  <article
                    className="evidence-card"
                    key={`${item.url}-${index}`}
                  >
                    <div className="evidence-top">
                      <span className="source-badge">
                        {item.source}
                      </span>

                      {item.published_date && (
                        <span className="published">
                          {item.published_date}
                        </span>
                      )}
                    </div>

                    <h4>{item.title}</h4>

                    <p>{item.content}</p>

                    <a
                      href={item.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="evidence-link"
                    >
                      View source
                      <ExternalLink size={14} />
                    </a>
                  </article>
                ))}
              </div>
            </div>
          </section>
        )}

        {!result && !loading && !error && (
          <section className="empty-state">
            <ShieldQuestion size={42} />

            <h3>No claim analyzed yet</h3>

            <p>
              Enter a factual statement above to start the verification
              process.
            </p>
          </section>
        )}
      </main>

      <footer className="footer">
        <span>ClaimCheck</span>
        <span>Evidence-based AI fact checking system</span>
      </footer>
    </div>
  );
}

export default App;