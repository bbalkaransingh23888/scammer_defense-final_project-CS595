// Optional fields from the Phase 1 API. The old MVP response still works.
export default function PhaseOneResults({ result }) {
  const explanation = result.explanation;
  const signs = result.warning_signs || [];
  const typeStatus = result.scam_type_status;
  return (
    <div className="phase-one-results">
      {explanation && (
        <section>
          <h3>Why the model made this prediction</h3>
          {explanation.recognized_features === 0 && (
            <p>No vocabulary features matched. Treat this prediction with particular caution.</p>
          )}
          <p>Words and phrases that influenced the model (not proof of fraud):</p>
          {[
            ["Supports scam classification", explanation.supports_scam],
            ["Supports legitimate classification", explanation.supports_legitimate],
          ].map(([heading, terms]) => (
            <div key={heading}>
              <h4>{heading}</h4>
              {terms?.length ? (
                <ul>{terms.map(({ term, contribution }) => (
                  <li key={term}><code>{term}</code> ({contribution > 0 ? "+" : ""}{contribution.toFixed(3)} log-odds)</li>
                ))}</ul>
              ) : <p>No matching contributing features.</p>}
            </div>
          ))}
        </section>
      )}
      {result.warning_signs && (
        <section>
          <h3>Potential warning signs</h3>
          <p>Rule-based checks, separate from the ML prediction.</p>
          {signs.length ? <ul>{signs.map(({ label, evidence }) => (
            <li key={label}>{label}: <q>{evidence}</q></li>
          ))}</ul> : <p>No configured warning signs matched; this does not establish safety.</p>}
        </section>
      )}
      {result.prediction === "scam" && typeStatus && (
        <section>
          <h3>Likely scam type</h3>
          {typeStatus === "classified" ? (
            <p><strong>{result.scam_type}</strong> — {Math.round(result.scam_type_confidence * 100)}% model confidence</p>
          ) : typeStatus === "uncertain" ? (
            <p>Unknown / uncertain category. The binary warning still applies.</p>
          ) : typeStatus === "not_trained" ? (
            <p>Category model has not been trained yet.</p>
          ) : <p>Category model is currently unavailable.</p>}
        </section>
      )}
    </div>
  );
}
