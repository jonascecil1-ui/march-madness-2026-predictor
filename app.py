"""
2026 March Madness Bracket Visualizer

Simulates the full 2026 NCAA Tournament using the trained model and
serves an interactive bracket at http://localhost:8080

Usage:
    python3 app.py
"""

from flask import Flask, render_template, jsonify
from pathlib import Path

from src.data import load_seed_results
from src.kaggle_features import load_regular_season, compute_season_stats
from src.model import MarchMadnessModel
from src.bracket_2026 import simulate_tournament

app = Flask(__name__)

print("── Loading model and 2026 data ──────────────────────────────")
model     = MarchMadnessModel.load(Path("models/kaggle_model.pkl"))
results   = load_regular_season()
stats     = compute_season_stats(2026, results)
seed_hist = load_seed_results()
print(f"  {len(stats)} teams loaded | model ready")

print("── Simulating 2026 tournament ───────────────────────────────")
BRACKET = simulate_tournament(stats, seed_hist, model)
print(f"  Champion: {BRACKET['champion']['name']} (seed {BRACKET['champion']['seed']})")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/bracket")
def bracket():
    return jsonify(BRACKET)


if __name__ == "__main__":
    print("\n  Open → http://localhost:8080\n")
    app.run(debug=False, port=8080)
