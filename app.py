import os
import pickle

from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load the trained vectorizer and model once, when the server starts
# ---------------------------------------------------------------------------
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)

CLASSES = list(model.classes_)
POS_INDEX = CLASSES.index("positive")
NEG_INDEX = CLASSES.index("negative")

MAX_CHARS = 3000

# ---------------------------------------------------------------------------
# Page (HTML + CSS + JS in one string)
# ---------------------------------------------------------------------------
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Review Sentiment Checker</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #eaf0f7;
    --panel: #ffffff;
    --ink: #172033;
    --muted: #5d6b82;
    --line: #d7e0ec;
    --accent: #2b45e8;
    --accent-dark: #1f33b8;
    --pos: #0e9f74;
    --neg: #e0445a;
    --neu: #e29a2b;
    --radius: 18px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    font-family: "Figtree", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.55;
    min-height: 100vh;
  }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 48px 24px 40px; }

  header { margin-bottom: 32px; max-width: 640px; }
  h1 {
    font-family: "Bricolage Grotesque", "Figtree", sans-serif;
    font-weight: 800;
    font-size: clamp(2rem, 4.6vw, 3.1rem);
    line-height: 1.05;
    letter-spacing: -0.02em;
    margin: 0 0 12px;
  }
  header p { margin: 0; color: var(--muted); font-size: 1.05rem; }

  .grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 24px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 28px;
    box-shadow: 0 10px 30px -18px rgba(23, 32, 51, 0.35);
  }

  label.title {
    display: block;
    font-family: "Bricolage Grotesque", sans-serif;
    font-weight: 600;
    font-size: 1.15rem;
    margin-bottom: 10px;
  }
  textarea {
    width: 100%;
    min-height: 190px;
    resize: vertical;
    font: inherit;
    color: var(--ink);
    background: #f7f9fc;
    border: 1.5px solid var(--line);
    border-radius: 12px;
    padding: 14px 16px;
    transition: border-color .15s, box-shadow .15s, background .15s;
  }
  textarea::placeholder { color: #93a0b4; }
  textarea:focus {
    outline: none;
    background: #fff;
    border-color: var(--accent);
    box-shadow: 0 0 0 4px rgba(43, 69, 232, 0.14);
  }

  .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 12px; }
  .count { color: var(--muted); font-size: .88rem; }

  .samples { margin-top: 18px; }
  .samples span { display: block; color: var(--muted); font-size: .92rem; margin-bottom: 8px; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip {
    font: inherit; font-size: .9rem;
    background: #eef2fb; color: var(--ink);
    border: 1px solid var(--line); border-radius: 999px;
    padding: 6px 14px; cursor: pointer;
    transition: background .15s, border-color .15s;
  }
  .chip:hover { background: #e1e8fa; border-color: #b9c6ea; }

  .actions { display: flex; gap: 10px; margin-top: 22px; }
  button.primary {
    flex: 1;
    font: inherit; font-weight: 600; font-size: 1.02rem;
    color: #fff; background: var(--accent);
    border: 0; border-radius: 12px;
    padding: 14px 20px; cursor: pointer;
    transition: background .15s, transform .05s;
  }
  button.primary:hover { background: var(--accent-dark); }
  button.primary:active { transform: translateY(1px); }
  button.primary:disabled { opacity: .65; cursor: progress; }
  button.ghost {
    font: inherit; font-weight: 600;
    color: var(--muted); background: transparent;
    border: 1.5px solid var(--line); border-radius: 12px;
    padding: 14px 20px; cursor: pointer;
  }
  button.ghost:hover { color: var(--ink); border-color: #b4c1d6; }
  button:focus-visible, .chip:focus-visible {
    outline: 3px solid rgba(43, 69, 232, 0.45); outline-offset: 2px;
  }

  /* ---------- Result panel ---------- */
  .result { text-align: center; }
  .empty { padding: 36px 8px; color: var(--muted); }
  .empty strong { display: block; color: var(--ink); font-family: "Bricolage Grotesque", sans-serif; font-size: 1.25rem; margin-bottom: 6px; }

  .gauge { width: 100%; max-width: 330px; margin: 0 auto; display: block; }
  .needle { transform-origin: 120px 120px; transition: transform 1.1s cubic-bezier(.2, .9, .25, 1.15); }

  .verdict {
    font-family: "Bricolage Grotesque", sans-serif;
    font-weight: 800;
    font-size: clamp(2rem, 5vw, 2.7rem);
    line-height: 1;
    letter-spacing: -0.02em;
    margin: 6px 0 6px;
  }
  .verdict.positive { color: var(--pos); }
  .verdict.negative { color: var(--neg); }
  .verdict.neutral  { color: var(--neu); }
  .sub { color: var(--muted); margin: 0 0 22px; }

  .stats { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 22px; }
  .stat { background: #f4f7fb; border: 1px solid var(--line); border-radius: 14px; padding: 14px; }
  .stat b { display: block; font-family: "Bricolage Grotesque", sans-serif; font-size: 1.8rem; line-height: 1.1; }
  .stat small { color: var(--muted); font-size: .88rem; }

  .bars { text-align: left; }
  .bar { margin-bottom: 12px; }
  .bar-head { display: flex; justify-content: space-between; font-size: .93rem; margin-bottom: 5px; font-weight: 500; }
  .track { height: 10px; background: #e8eef6; border-radius: 99px; overflow: hidden; }
  .fill { height: 100%; width: 0; border-radius: 99px; transition: width .9s cubic-bezier(.2, .8, .2, 1); }
  .fill.pos { background: var(--pos); }
  .fill.neg { background: var(--neg); }

  .note {
    margin-top: 14px; padding: 10px 14px; border-radius: 10px;
    background: #fff6e6; color: #7a5200; font-size: .92rem; text-align: left;
  }
  .error {
    margin-top: 14px; padding: 10px 14px; border-radius: 10px;
    background: #fdebee; color: #a2182f; font-size: .94rem;
  }
  [hidden] { display: none !important; }

  footer { margin-top: 28px; color: var(--muted); font-size: .88rem; }

  @media (prefers-reduced-motion: reduce) {
    .needle, .fill { transition: none; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Is this review positive or negative?</h1>
    <p>Paste a customer review and get its sentiment with a score out of 100.</p>
  </header>

  <main class="grid">
    <section class="card" aria-labelledby="review-label">
      <label class="title" id="review-label" for="review">Your review</label>
      <textarea id="review" maxlength="3000" placeholder="Example: The delivery was quick and the quality is better than I expected."></textarea>
      <div class="row">
        <span class="count" id="count">0 / 3000</span>
      </div>

      <div class="samples">
        <span>No review handy? Try one of these:</span>
        <div class="chips">
          <button type="button" class="chip" data-text="Absolutely loved it. Great quality, fast delivery and excellent value for the price.">Happy customer</button>
          <button type="button" class="chip" data-text="Terrible experience. The product broke after two days and support never replied.">Unhappy customer</button>
          <button type="button" class="chip" data-text="The design is nice but the battery life is poor and it feels overpriced.">Mixed feelings</button>
        </div>
      </div>

      <div class="actions">
        <button class="primary" id="analyze" type="button">Analyze sentiment</button>
        <button class="ghost" id="clear" type="button">Clear</button>
      </div>
      <div class="error" id="error" role="alert" hidden></div>
    </section>

    <section class="card result" aria-live="polite">
      <div class="empty" id="empty">
        <strong>Your result will show up here</strong>
        Enter a review on the left and select Analyze sentiment.
      </div>

      <div id="output" hidden>
        <svg class="gauge" viewBox="0 0 240 140" role="img" aria-label="Sentiment gauge">
          <defs>
            <linearGradient id="arc" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stop-color="#e0445a"/>
              <stop offset="50%" stop-color="#e29a2b"/>
              <stop offset="100%" stop-color="#0e9f74"/>
            </linearGradient>
          </defs>
          <path d="M 20 120 A 100 100 0 0 1 220 120" fill="none" stroke="#e8eef6" stroke-width="20" stroke-linecap="round"/>
          <path d="M 20 120 A 100 100 0 0 1 220 120" fill="none" stroke="url(#arc)" stroke-width="20" stroke-linecap="round"/>
          <g class="needle" id="needle" style="transform: rotate(-90deg)">
            <line x1="120" y1="120" x2="120" y2="38" stroke="#172033" stroke-width="4" stroke-linecap="round"/>
          </g>
          <circle cx="120" cy="120" r="9" fill="#172033"/>
          <text x="20" y="138" font-size="11" fill="#5d6b82" text-anchor="middle">0</text>
          <text x="220" y="138" font-size="11" fill="#5d6b82" text-anchor="middle">100</text>
        </svg>

        <div class="verdict" id="verdict"></div>
        <p class="sub" id="sub"></p>

        <div class="stats">
          <div class="stat"><b id="score"></b><small>Positive score (out of 100)</small></div>
          <div class="stat"><b id="conf"></b><small>Model confidence</small></div>
        </div>

        <div class="bars">
          <div class="bar">
            <div class="bar-head"><span>Positive</span><span id="pos-val"></span></div>
            <div class="track"><div class="fill pos" id="pos-bar"></div></div>
          </div>
          <div class="bar">
            <div class="bar-head"><span>Negative</span><span id="neg-val"></span></div>
            <div class="track"><div class="fill neg" id="neg-bar"></div></div>
          </div>
        </div>
        <div class="note" id="note" hidden></div>
      </div>
    </section>
  </main>

  <footer>Tip: press Ctrl + Enter inside the text box to analyze quickly.</footer>
</div>

<script>
  const $ = (id) => document.getElementById(id);
  const review = $("review");

  function updateCount() { $("count").textContent = review.value.length + " / 3000"; }
  review.addEventListener("input", updateCount);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      review.value = chip.dataset.text;
      updateCount();
      analyze();
    });
  });

  $("clear").addEventListener("click", () => {
    review.value = "";
    updateCount();
    $("error").hidden = true;
    $("output").hidden = true;
    $("empty").hidden = false;
    $("needle").style.transform = "rotate(-90deg)";
    review.focus();
  });

  review.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") analyze();
  });
  $("analyze").addEventListener("click", analyze);

  async function analyze() {
    const text = review.value.trim();
    const err = $("error");
    err.hidden = true;

    if (!text) {
      err.textContent = "Enter a review first, then select Analyze sentiment.";
      err.hidden = false;
      return;
    }

    const btn = $("analyze");
    btn.disabled = true;
    btn.textContent = "Analyzing...";

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review: text })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Something went wrong.");
      show(data);
    } catch (e) {
      err.textContent = e.message || "Could not reach the server. Check your connection and try again.";
      err.hidden = false;
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyze sentiment";
    }
  }

  function show(d) {
    $("empty").hidden = true;
    $("output").hidden = false;

    const label = d.sentiment;                // Positive / Negative / Neutral
    const cls = label.toLowerCase();
    const verdict = $("verdict");
    verdict.textContent = label;
    verdict.className = "verdict " + cls;

    const subs = {
      positive: "The review leans positive.",
      negative: "The review leans negative.",
      neutral: "The review is mixed or close to neutral."
    };
    $("sub").textContent = subs[cls];

    $("score").textContent = d.score.toFixed(1);
    $("conf").textContent = d.confidence.toFixed(1) + "%";
    $("pos-val").textContent = d.positive.toFixed(1) + "%";
    $("neg-val").textContent = d.negative.toFixed(1) + "%";

    // reset first so the animation replays on every analysis
    $("pos-bar").style.width = "0%";
    $("neg-bar").style.width = "0%";
    $("needle").style.transform = "rotate(-90deg)";
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $("pos-bar").style.width = d.positive + "%";
      $("neg-bar").style.width = d.negative + "%";
      $("needle").style.transform = "rotate(" + (d.score * 1.8 - 90) + "deg)";
    }));

    const note = $("note");
    if (d.note) { note.textContent = d.note; note.hidden = false; } else { note.hidden = true; }
  }

  updateCount();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return Response(HTML, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("review", "")).strip()

    if not text:
        return jsonify(error="Enter a review first, then select Analyze sentiment."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Reviews can be up to {MAX_CHARS} characters long."), 400

    features = vectorizer.transform([text])
    probs = model.predict_proba(features)[0]

    positive = float(probs[POS_INDEX]) * 100
    negative = float(probs[NEG_INDEX]) * 100

    # The model is binary. Scores close to 50 are shown as "Neutral".
    if 40 <= positive <= 60:
        sentiment = "Neutral"
    elif positive > 60:
        sentiment = "Positive"
    else:
        sentiment = "Negative"

    note = None
    if features.nnz == 0:
        note = ("None of the words in this review were recognized by the model, "
                "so this result is only a guess. Try a longer review in English.")

    return jsonify(
        sentiment=sentiment,
        score=round(positive, 1),          # 0-100, higher = more positive
        confidence=round(max(positive, negative), 1),
        positive=round(positive, 1),
        negative=round(negative, 1),
        note=note,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
