"""
KenPom 2026 data loader.

Parses the raw KenPom ratings page (pasted as text) into a clean DataFrame,
maps team names to Kaggle TeamIDs using MTeamSpellings.csv, and exposes
a single function: load_kenpom_2026().
"""

import re
from typing import Optional
import pandas as pd
from pathlib import Path

KAGGLE = Path(__file__).parent.parent / "data" / "kaggle"
RAW    = Path(__file__).parent.parent / "data" / "raw"


def load_kenpom_2026() -> pd.DataFrame:
    """
    Load cleaned KenPom 2026 ratings.
    Returns a DataFrame indexed by Kaggle TeamID with columns:
      kp_rank, kp_adj_em, kp_adj_o, kp_adj_d, kp_adj_t, kp_luck, kp_sos
    """
    path = RAW / "kenpom_2026.csv"
    if not path.exists():
        raise FileNotFoundError(
            "data/raw/kenpom_2026.csv not found. Run: python3 src/kenpom.py"
        )
    df = pd.read_csv(path)
    return df.set_index("TeamID")


def parse_and_save(raw_path: Path, out_path: Path):
    """
    Parse the raw KenPom text file and save a clean CSV.
    Also maps team names to Kaggle TeamIDs.

    Raw format (one row per team, tab/space separated):
      Rk  Team  Conf  W-L  adj_em  adj_o  adj_o_rank  adj_d  adj_d_rank
          adj_t  adj_t_rank  luck  luck_rank  sos_em  sos_em_rank
          sos_o  sos_o_rank  sos_d  sos_d_rank  ncsos  ncsos_rank
    """
    spellings = _load_spellings()

    rows = []
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Skip header/divider lines
            if line.startswith("Rk") or line.startswith("Strength"):
                continue

            parsed = _parse_row(line)
            if parsed is None:
                continue

            team_id = _resolve_id(parsed["team_clean"], spellings)
            if team_id is None:
                continue

            rows.append({
                "TeamID":    team_id,
                "TeamName":  parsed["team_clean"],
                "kp_rank":   parsed["rank"],
                "kp_adj_em": parsed["adj_em"],
                "kp_adj_o":  parsed["adj_o"],
                "kp_adj_d":  parsed["adj_d"],
                "kp_adj_t":  parsed["adj_t"],
                "kp_luck":   parsed["luck"],
                "kp_sos":    parsed["sos_em"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} teams → {out_path}")

    # Report any tournament teams that failed to map
    _check_tourney_coverage(df)
    return df


def _parse_row(line: str) -> Optional[dict]:
    """
    Parse one KenPom data row (tab-separated) into a dict of values.
    Columns: Rk | Team (with seed) | Conf | W-L | adj_em | adj_o | adj_o_rank |
             adj_d | adj_d_rank | adj_t | adj_t_rank | luck | luck_rank |
             sos_em | sos_em_rank | ...
    """
    cols = line.split("\t")
    if len(cols) < 9:
        return None

    try:
        rank = int(cols[0])
    except ValueError:
        return None

    # cols[1] = "Duke 1", cols[2] = conf, cols[3] = W-L, cols[4]+ = stats
    team_raw   = cols[1].strip()
    team_clean = re.sub(r"\s+\d+$", "", team_raw).strip()

    nums = []
    for tok in cols[4:]:
        try:
            nums.append(float(tok.replace("+", "").strip()))
        except ValueError:
            break

    # Need at least 10 values: adj_em, adj_o, rank, adj_d, rank,
    #                          adj_t, rank, luck, rank, sos_em
    if len(nums) < 9:
        return None

    return {
        "rank":       rank,
        "team_raw":   team_raw,
        "team_clean": team_clean,
        "adj_em":     nums[0],
        "adj_o":      nums[1],
        # nums[2] = adj_o rank (skip)
        "adj_d":      nums[3],
        # nums[4] = adj_d rank (skip)
        "adj_t":      nums[5],
        # nums[6] = adj_t rank (skip)
        "luck":       nums[7],
        # nums[8] = luck rank (skip)
        "sos_em":     nums[9] if len(nums) > 9 else 0.0,
    }


def _load_spellings() -> dict:
    """Load MTeamSpellings as {lowercase_spelling: TeamID}."""
    df = pd.read_csv(KAGGLE / "MTeamSpellings.csv", encoding="latin-1")
    return {row["TeamNameSpelling"].lower(): int(row["TeamID"])
            for _, row in df.iterrows()}


def _resolve_id(team_raw: str, spellings: dict) -> Optional[int]:
    """
    Try to find a Kaggle TeamID for a KenPom team name.
    Attempts multiple normalizations before giving up.
    """
    # KenPom-specific overrides (names that don't match any spelling)
    OVERRIDES = {
        "n.c. state":       1301,
        "nc state":         1301,
        "saint mary's":     1388,
        "st. mary's":       1388,
        "connecticut":      1163,
        "uconn":            1163,
        "iowa st.":         1235,
        "iowa state":       1235,
        "michigan st.":     1277,
        "michigan state":   1277,
        "north dakota st.": 1295,
        "northern iowa":    1320,
        "cal baptist":      1465,
        "kennesaw st.":     1244,
        "kennesaw":         1244,
        "mcneese":          1270,
        "mcneese st.":      1270,
        "queens":           1474,
        "queens (nc)":      1474,
        "liu":              1254,
        "liu brooklyn":     1254,
        "prairie view a&m": 1341,
        "prairie view":     1341,
        "vcu":              1433,
        "ucf":              1416,
        "byu":              1140,
        "smu":              1374,
        "tcu":              1395,
        "wright st.":       1460,
        "wright state":     1460,
        "n. carolina":      1314,
        "north carolina":   1314,
        "n. dakota st.":    1295,
        "miami (fl)":       1274,
        "miami fl":         1274,
        "miami (oh)":       1275,
        "miami oh":         1275,
        "saint louis":      1387,
        "st. louis":        1387,
        "st. john's":       1385,
        "saint john's":     1385,
        "tennessee st.":    1398,
        "tennessee state":  1398,
        "texas a&m":        1401,
        "santa clara":      1365,
    }

    candidates = [
        team_raw.lower(),
        team_raw.lower().replace(".", ""),
        team_raw.lower().replace("st.", "st"),
        team_raw.lower().replace("'", "`"),
    ]

    for c in candidates:
        if c in OVERRIDES:
            return OVERRIDES[c]
        if c in spellings:
            return spellings[c]

    return None


def _check_tourney_coverage(df: pd.DataFrame):
    """Print any 2026 tournament teams missing from the parsed data."""
    tourney_ids = {
        1181, 1163, 1276, 1196, 1222, 1112, 1235, 1438, 1211, 1277, 1228,
        1242, 1104, 1116, 1304, 1403, 1246, 1274, 1417, 1388, 1326, 1437,
        1208, 1155, 1429, 1395, 1387, 1234, 1401, 1365, 1416, 1281, 1378,
        1433, 1228, 1335, 1270, 1407, 1314, 1320, 1103, 1219, 1218, 1465,
        1244, 1295, 1250, 1140, 1400, 1301, 1202, 1225, 1398, 1474, 1254,
        1373, 1420, 1224, 1341, 1275, 1374, 1460, 1397, 1345,
    }
    mapped = set(df["TeamID"].astype(int).tolist())
    missing = tourney_ids - mapped
    if missing:
        print(f"  Warning: {len(missing)} tournament team IDs not mapped: {missing}")
    else:
        print(f"  All tournament teams mapped successfully.")


if __name__ == "__main__":
    import sys

    raw = RAW / "kenpom_2026_raw.txt"
    out = RAW / "kenpom_2026.csv"

    if not raw.exists():
        print(f"Paste KenPom data into: {raw}")
        print("Then re-run this script.")
        sys.exit(1)

    parse_and_save(raw, out)
