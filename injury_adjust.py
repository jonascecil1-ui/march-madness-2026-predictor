"""
Apply injury adjustments to 2026 predictions CSV.

Adjusts win probabilities based on confirmed injuries that occurred
after the regular season stats were computed — the model doesn't know
about these because they happened too late to show up in season averages.

Sources: The Athletic (March 17-18, 2026), NBC Sports (March 17, 2026)

Key distinction:
  - Season-ending injuries: apply to ALL matchups (player never returns)
  - First-weekend-only injuries: apply ONLY within same region
    (cross-region matchups can only happen in Final Four/Championship
     by which point the player would be back)
"""

import pandas as pd
import numpy as np
from pathlib import Path

IN_FILE  = Path("submissions/2026_predictions.csv")
OUT_FILE = Path("submissions/2026_predictions_injury_adjusted.csv")

# ── Season-ending injuries: apply everywhere ──────────────────────────────────
SEASON_OUT = {
    1403: -0.10,  # Texas Tech  — Toppin (ACL Feb 17): 21.8pts/10.8reb, went 3-3 without him
                  #               + Anderson/Watts also banged up entering tournament
    1140: -0.07,  # BYU         — Saunders (ACL Feb 14): key wing, 5-5 without him
    1437: -0.07,  # Villanova   — Hodge (ACL late Feb): 2nd-best Net Rating on roster
    1155: -0.06,  # Clemson     — Welling (ACL, ACC tourney): very recent, force on both ends
    1277: -0.04,  # Michigan St — Ugochukwu (foot surgery early Feb): reliant on Fears now
    1276: -0.03,  # Michigan    — Cason (ACL late Feb): explosive bench scorer
}

# ── First-weekend-only injuries: apply within same region only ────────────────
# These players are expected back for Sweet 16 / later rounds.
FIRST_WEEKEND_OUT = {
    1257: -0.10,  # Louisville  — Brown (back): confirmed out first weekend only
    1181: -0.03,  # Duke        — Foster (out) + Ngongba (doubtful R1): won ACC without them
}

# ── Questionable / nagging: apply everywhere but smaller penalty ──────────────
QUESTIONABLE = {
    1104: -0.08,  # Alabama     — Holloway arrested (felony charge, questionable): #2 scorer
    1246: -0.04,  # Kentucky    — Quaintance (knee): key frontcourt, questionable
    1326: -0.03,  # Ohio State  — Chatman (groin): starting guard, questionable
    1314: -0.03,  # N Carolina  — Wilson out (broken thumb): already rated weak by model
    1374: -0.03,  # SMU         — Edwards (ankle): expected to play but not 100%
    1400: -0.02,  # Texas       — Traore (knee): First Four team, questionable
}

# ── Positive: player returning ────────────────────────────────────────────────
RETURNING = {
    1458: +0.02,  # Wisconsin   — Winter return uncertain (NBC: questionable, Athletic: likely)
}

# ── Region membership (determines if teams can meet before Final Four) ────────
# Teams in the same region can meet in R64/R32/S16/E8.
# Teams in different regions can only meet in Final Four or Championship.
REGIONS = {
    1181: "East",  1373: "East",  1326: "East",  1395: "East",
    1385: "East",  1320: "East",  1242: "East",  1465: "East",
    1257: "East",  1378: "East",  1277: "East",  1295: "East",
    1417: "East",  1416: "East",  1163: "East",  1202: "East",

    1196: "South", 1341: "South", 1155: "South", 1234: "South",
    1435: "South", 1270: "South", 1304: "South", 1407: "South",
    1314: "South", 1433: "South", 1228: "South", 1335: "South",
    1388: "South", 1401: "South", 1222: "South", 1225: "South",
    1250: "South",  # Lehigh (First Four loser, not used but included for safety)

    1112: "West",  1254: "West",  1437: "West",  1429: "West",
    1458: "West",  1219: "West",  1116: "West",  1218: "West",
    1140: "West",  1400: "West",  1301: "West",  1211: "West",
    1244: "West",  1274: "West",  1281: "West",  1345: "West",
    1474: "West",

    1276: "Midwest", 1420: "Midwest", 1224: "Midwest", 1208: "Midwest",
    1387: "Midwest", 1403: "Midwest", 1103: "Midwest", 1104: "Midwest",
    1220: "Midwest", 1397: "Midwest", 1275: "Midwest", 1374: "Midwest",
    1438: "Midwest", 1460: "Midwest", 1246: "Midwest", 1365: "Midwest",
    1235: "Midwest", 1398: "Midwest",
}


def same_region(id_a: int, id_b: int) -> bool:
    return REGIONS.get(id_a) == REGIONS.get(id_b) and REGIONS.get(id_a) is not None


def adjust(row: pd.Series) -> float:
    higher_id = int(row["HigherSeedID"])
    lower_id  = int(row["LowerSeedID"])
    prob      = float(row["Predictions"])
    delta     = 0.0

    same = same_region(higher_id, lower_id)

    for adj_map, region_gated in [
        (SEASON_OUT,        False),   # applies everywhere
        (FIRST_WEEKEND_OUT, True),    # applies only within same region
        (QUESTIONABLE,      False),   # applies everywhere
        (RETURNING,         False),   # applies everywhere
    ]:
        for team_id, d in adj_map.items():
            if region_gated and not same:
                continue
            if team_id == higher_id:
                delta += d
            elif team_id == lower_id:
                delta -= d

    return float(np.clip(prob + delta, 0.01, 0.99))


def main():
    df = pd.read_csv(IN_FILE)
    original = df["Predictions"].copy()

    df["Predictions"] = df.apply(adjust, axis=1)

    changed = (df["Predictions"] - original).abs() > 0.001
    print(f"Adjusted {changed.sum()} matchups")
    print()

    # Show the biggest changes
    df["delta"] = df["Predictions"] - original
    moved = df[changed].copy()
    moved = moved.reindex(moved["delta"].abs().sort_values(ascending=False).index)

    print("Biggest adjustments:")
    print(moved[["HigherSeed","HigherSeedNum","LowerSeed","LowerSeedNum",
                 "Predictions","delta"]].head(20).to_string(index=False))

    df = df.drop(columns=["delta"])
    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved → {OUT_FILE}")


if __name__ == "__main__":
    main()
