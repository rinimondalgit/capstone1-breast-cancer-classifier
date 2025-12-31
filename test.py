import argparse
import base64
import json
import requests
from pathlib import Path


def b64_from_path(path: str) -> str:
    data = Path(path).read_bytes()
    return base64.b64encode(data).decode("utf-8")


def b64_from_url(url: str) -> str:
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    return base64.b64encode(r.content).decode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="Image URL")
    ap.add_argument("--path", default=None, help="Local image path")
    ap.add_argument("--endpoint", default="http://localhost:9000/2015-03-31/functions/function/invocations")
    args = ap.parse_args()

    if not args.url and not args.path:
        raise SystemExit("Provide --url or --path")

    if args.url:
        img_b64 = b64_from_url(args.url)
    else:
        img_b64 = b64_from_path(args.path)

    payload = {"image": img_b64}
    resp = requests.post(args.endpoint, json=payload, timeout=60)
    print("Status:", resp.status_code)
    print(json.dumps(resp.json(), indent=2))


if __name__ == "__main__":
    main()
