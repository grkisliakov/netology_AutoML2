"""Download monthly NYC TLC Yellow Taxi parquet files (2024 by default).

Primary source: HuggingFace mirror; fallback: official TLC CloudFront URL.
Existing non-empty files are skipped. Uses urllib only.
"""
import argparse
import os
import sys
import urllib.request

ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]

PRIMARY_URL = (
    "https://huggingface.co/datasets/dknoxon/nyc-tlc-yellow-2024-25/resolve/main/"
    "year%3D{year}/month%3D{mm}/yellow_tripdata_{year}-{mm}.parquet"
)
FALLBACK_URL = (
    "https://d37ci6nxgnak34.cloudfront.net/ic/tlc/yellow_tripdata_{year}-{mm}.parquet"
)


def parse_months(value: str):
    months = [m.strip() for m in value.split(",") if m.strip()]
    valid = [m for m in ALL_MONTHS]
    for m in months:
        if m not in valid:
            raise ValueError(f"invalid month {m!r}; expected comma list of 01..12")
    return months


def download(url: str, dest: str) -> None:
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    os.replace(tmp, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download NYC TLC yellow taxi parquet files")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument(
        "--months",
        default=",".join(ALL_MONTHS),
        help="comma-separated month list, e.g. 01,02,12 (default: all 01-12)",
    )
    parser.add_argument("--dest", default="data/raw")
    args = parser.parse_args()

    months = parse_months(args.months)
    os.makedirs(args.dest, exist_ok=True)

    for mm in months:
        filename = f"yellow_tripdata_{args.year}-{mm}.parquet"
        dest = os.path.join(args.dest, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"[skip] {dest} ({os.path.getsize(dest)} bytes)")
            continue

        urls = [
            PRIMARY_URL.format(year=args.year, mm=mm),
            FALLBACK_URL.format(year=args.year, mm=mm),
        ]
        last_err = None
        for url in urls:
            try:
                print(f"[download] {mm}: {url}")
                download(url, dest)
                print(f"[ok] {dest} ({os.path.getsize(dest)} bytes)")
                last_err = None
                break
            except Exception as exc:  # try next source
                last_err = exc
                print(f"[warn] failed {url}: {exc}", file=sys.stderr)
                if os.path.exists(dest + ".part"):
                    os.remove(dest + ".part")
        if last_err is not None:
            raise RuntimeError(f"failed to download {filename}: {last_err}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
