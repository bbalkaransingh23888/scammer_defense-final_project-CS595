import { useMemo, useState } from "react";
import { analyzeMessage } from "./api";
import PhaseOneResults from "./PhaseOneResults";
import "./phase-one.css";

const EXAMPLES = [
  {
    label: "Suspicious example",
    text: "Your account has been locked. Verify your password within 30 minutes at this link or access will be permanently disabled.",
  },
  {
    label: "Legitimate example",
    text: "Reminder: our project meeting is tomorrow at 10 AM. The agenda is attached in the shared drive.",
  },
];

function percent(value) {
  return `${Math.round((value || 0) * 100)}%`;
}

export default function App() {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const isScam = result?.prediction === "scam";

  const statusText = useMemo(() => {
    if (!result) return "No message analyzed yet";
    return isScam ? "Potential scam detected" : "Message appears legitimate";
  }, [result, isScam]);

  async function handleSubmit(event) {
    event.preventDefault();
    const cleanMessage = message.trim();
    if (!cleanMessage) {
      setError("Paste or type a message before analyzing it.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const data = await analyzeMessage(cleanMessage);
      setResult(data);
    } catch (err) {
      setError(err.hint ? `${err.message} ${err.hint}` : err.message);
    } finally {
      setLoading(false);
    }
  }

  function loadExample(text) {
    setMessage(text);
    setResult(null);
    setError("");
  }

  return (
    <main className="page-shell">
      <section className="hero">
        <p className="eyebrow">AI-powered scam and phishing detection</p>
        <h1>Scammer Defense</h1>
        <p className="hero-copy">
          Paste a suspicious message and the MVP model will classify it as
          scam/phishing or legitimate.
        </p>
      </section>

      <section className="workspace">
        <form className="card input-card" onSubmit={handleSubmit}>
          <div className="card-heading">
            <div>
              <p className="step">Step 1</p>
              <h2>Enter a message</h2>
            </div>
            <span className="counter">{message.length}/20,000</span>
          </div>

          <textarea
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            maxLength={20000}
            placeholder="Paste a suspicious email or message. Remove private information first."
            aria-label="Message to analyze"
          />

          <p className="disclaimer">Research prototype trained on email text. Remove passwords, account numbers and personal information before submitting.</p>
          <div className="examples">
            {EXAMPLES.map((example) => (
              <button
                type="button"
                className="secondary-button"
                key={example.label}
                onClick={() => loadExample(example.text)}
              >
                {example.label}
              </button>
            ))}
          </div>

          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? "Analyzing…" : "Analyze message"}
          </button>

          {error && <p className="error-box">{error}</p>}
        </form>

        <section className="card result-card" aria-live="polite">
          <p className="step">Step 2</p>
          <h2>Result</h2>

          {!result ? (
            <div className="empty-state">
              <div className="shield">SD</div>
              <p>{statusText}</p>
              <span>Your prediction will appear here.</span>
            </div>
          ) : (
            <div className={`result ${isScam ? "danger" : "safe"}`}>
              <span className="result-label">{statusText}</span>
              <strong className="result-value">
                {isScam ? "SCAM / PHISHING" : "LEGITIMATE"}
              </strong>

              <div className="metric-grid">
                <div className="metric">
                  <span>Model confidence</span>
                  <strong>{percent(result.confidence)}</strong>
                </div>
                <div className="metric">
                  <span>Scam probability</span>
                  <strong>{percent(result.scam_probability)}</strong>
                </div>
                <div className="metric">
                  <span>Legitimate probability</span>
                  <strong>{percent(result.legitimate_probability)}</strong>
                </div>
              </div>

              <PhaseOneResults result={result} />

              <p className="model-note">
                Model: <code>{result.model}</code>
              </p>
              <p className="disclaimer">
                This prediction is informational and should not be treated as a
                guarantee that a message is safe or fraudulent.
              </p>
            </div>
          )}
        </section>
      </section>
    </main>
  );
}
