import { useCallback, useEffect, useState } from "react";
import { ApiRequestError, addReview, listReviews } from "../api";
import { DECISION_TEXT } from "../format";
import type { Decision, Review } from "../types";

const msg = (e: unknown) => (e instanceof ApiRequestError ? `${e.message} (${e.code})` : "Unexpected error.");

/** Human opinion on a REVIEW result. Stored beside the system's verdict; it is not ground truth. */
export default function ReviewPanel({ inspectionId, onSaved }: { inspectionId: string; onSaved: () => void }) {
  const [reviews, setReviews] = useState<Review[] | null>(null);
  const [decision, setDecision] = useState<Decision>("unsure");
  const [reviewer, setReviewer] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    listReviews(inspectionId).then(setReviews).catch((e) => setError(msg(e)));
  }, [inspectionId]);
  useEffect(load, [load]);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!reviewer.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await addReview(inspectionId, decision, reviewer.trim(), note.trim());
      setNote("");
      load();
      onSaved();
    } catch (err) {
      setError(msg(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel" aria-label="Human review">
      <h3>Human review</h3>
      <p className="muted">Your opinion is recorded next to the system's result. It does not change the verdict.</p>
      {error && <p className="error" role="alert">{error}</p>}
      {reviews && reviews.length > 0 && (
        <ul>
          {reviews.map((r) => (
            <li key={r.review_id}>
              <strong>{DECISION_TEXT[r.decision]}</strong> · {r.reviewer} · {new Date(r.created_at).toLocaleString()}
              {r.note && <> — {r.note}</>}
            </li>
          ))}
        </ul>
      )}
      <form onSubmit={submit}>
        <label>
          Decision
          <select value={decision} onChange={(e) => setDecision(e.target.value as Decision)} disabled={busy}>
            <option value="confirm_pass">Looks fine (confirm pass)</option>
            <option value="confirm_fail">Defect (confirm fail)</option>
            <option value="unsure">Unsure</option>
          </select>
        </label>
        <label>
          Reviewer
          <input type="text" value={reviewer} maxLength={80} onChange={(e) => setReviewer(e.target.value)} disabled={busy} />
        </label>
        <label>
          Note
          <textarea value={note} maxLength={500} rows={2} onChange={(e) => setNote(e.target.value)} disabled={busy} />
        </label>
        <button type="submit" disabled={busy || !reviewer.trim()}>Save review</button>
      </form>
    </section>
  );
}