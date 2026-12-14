"""Download/refresh all inputs into data/raw/ (DeFiLlama, FRED, onchain curve history).

    .venv/bin/python scripts/fetch_data.py
The curve history reads archive state from free public RPCs; it takes ~10-20 min per
asset and checkpoints to data/raw/curve_samples_<ASSET>.json, so re-running resumes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kairos.data import build_panel  # noqa: E402
from kairos.onchain import curve_history  # noqa: E402

if __name__ == "__main__":
    build_panel(refresh=True)
    for asset in ("USDC", "USDT"):
        for attempt in range(5):
            try:
                print(curve_history(asset, refresh=True).drop(columns="strategy").to_string())
                break
            except Exception as e:  # rate limits on free RPCs: resume from checkpoint
                print(f"{asset}: retry {attempt + 1} after {e!r:.120}")
