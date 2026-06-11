#!/usr/bin/env python3
"""Update market, sector, or stock sentiment parameters."""

import argparse
import json
from datetime import datetime

from sentiment_overlay import SENTIMENT_PATH, load_sentiment_context


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=("market", "sector", "stock"), required=True)
    parser.add_argument("--key", help="Sector name or stock code")
    parser.add_argument("--score", type=float, required=True, help="-1 bearish to +1 bullish")
    parser.add_argument("--confidence", type=float, required=True, help="0 to 1")
    args = parser.parse_args()
    if args.level != "market" and not args.key:
        parser.error("--key is required for sector and stock sentiment")
    if not -1 <= args.score <= 1 or not 0 <= args.confidence <= 1:
        parser.error("score must be -1..1 and confidence must be 0..1")

    context = load_sentiment_context()
    payload = {"score": args.score, "confidence": args.confidence}
    if args.level == "market":
        context["market"] = payload
    elif args.level == "sector":
        context.setdefault("sectors", {})[args.key] = payload
    else:
        context.setdefault("stocks", {})[args.key] = payload
    context["generated_at"] = datetime.now().isoformat(timespec="seconds")
    SENTIMENT_PATH.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {args.level} sentiment: {args.key or 'market'} {payload}")


if __name__ == "__main__":
    main()
