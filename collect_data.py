"""
collect_data.py
---------------
Downloads parquet shards from the Lichess/standard-chess-games HuggingFace dataset,
filters to high-Elo rapid games with Stockfish evals, and saves the result as a CSV
of raw game records (one row per game, movetext preserved).

Usage:
    python collect_data.py

Output:
    filtered_games.csv   — game-level records ready for move-level parsing

Columns in filtered_games.csv:
    game_id, White, Black, WhiteElo, BlackElo, TimeControl, movetext
"""

import pandas as pd
from huggingface_hub import hf_hub_url

# ── Configuration ────────────────────────────────────────────────────────────
YEAR         = 2024
MONTH        = 1
TOTAL_SHARDS = 421

MIN_ELO     = 2000
RAPID_MIN_S = 301
RAPID_MAX_S = 1799

OUTPUT_FILE = "filtered_games_big.csv"
# ─────────────────────────────────────────────────────────────────────────────


def shard_url(shard_index: int) -> str:
    filename = (
        f"data/year={YEAR}/month={MONTH:02d}/"
        f"train-{shard_index:05d}-of-{TOTAL_SHARDS:05d}.parquet"
    )
    return hf_hub_url(
        repo_id="Lichess/standard-chess-games",
        filename=filename,
        repo_type="dataset",
    )


def parse_time_control(tc: str) -> int | None:
    """Return estimated game duration in seconds, or None if unparseable."""
    try:
        if "+" in tc:
            initial, increment = tc.split("+", 1)
            return int(initial) + 40 * int(increment)
        else:
            return int(tc)
    except Exception:
        return None


def is_rapid(tc: str) -> bool:
    duration = parse_time_control(tc)
    return duration is not None and RAPID_MIN_S <= duration <= RAPID_MAX_S


def has_eval_and_clk(movetext: str) -> bool:
    return "%eval" in movetext and "%clk" in movetext


def load_and_filter_shard(shard_index: int) -> pd.DataFrame:
    """Load one parquet shard and return qualifying rows, or empty DataFrame on failure."""
    url = shard_url(shard_index)
    try:
        cols = ["White", "Black", "WhiteElo", "BlackElo", "TimeControl", "movetext"]
        df = pd.read_parquet(url, columns=cols, engine="pyarrow")
    except Exception as e:
        print(f"  [shard {shard_index:05d}] skip — {e}")
        return pd.DataFrame()

    n_raw = len(df)

    df["WhiteElo"] = pd.to_numeric(df["WhiteElo"], errors="coerce")
    df["BlackElo"]  = pd.to_numeric(df["BlackElo"],  errors="coerce")
    df = df.dropna(subset=["WhiteElo", "BlackElo"])
    df = df[(df["WhiteElo"] >= MIN_ELO) & (df["BlackElo"] >= MIN_ELO)]
    df = df[df["TimeControl"].apply(is_rapid)]
    df = df[df["movetext"].apply(has_eval_and_clk)]

    n_kept = len(df)
    print(f"  [shard {shard_index:05d}] {n_raw:>7,} rows → {n_kept:>5,} qualifying")
    return df


def main():
    print(f"Collecting high-Elo rapid games with Stockfish evals — {YEAR}-{MONTH:02d}")
    print(f"Filters: Elo >= {MIN_ELO}, rapid ({RAPID_MIN_S}–{RAPID_MAX_S}s), %eval + %clk\n")

    frames: list[pd.DataFrame] = []
    for shard_idx in range(TOTAL_SHARDS):
        df_shard = load_and_filter_shard(shard_idx)
        if not df_shard.empty:
            frames.append(df_shard)

    if not frames:
        print("ERROR: No qualifying games found.")
        return

    result = pd.concat(frames, ignore_index=True)
    result.insert(0, "game_id", range(len(result)))

    result.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(result):,} games to '{OUTPUT_FILE}'")
    print(f"Columns: {result.columns.tolist()}")
    print(result[["WhiteElo", "BlackElo"]].describe().to_string())


if __name__ == "__main__":
    main()