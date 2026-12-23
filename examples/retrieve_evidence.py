"""Retrieve evidence from a local Enterprise RAG service.

Start the API as described in the README, then run:
    python examples/retrieve_evidence.py
For a deterministic synthetic response without starting a server:
    python examples/retrieve_evidence.py --offline-demo

The endpoint returns raw local corpus text without authentication. Keep the
service on loopback, and do not publish sensitive corpus text or client output.
"""
import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ENDPOINT = "http://127.0.0.1:8000/retrieve"
QUESTION = "How many days of annual paid leave accrue?"


def retrieve(question):
    request = Request(
        ENDPOINT,
        data=json.dumps({"question": question, "k": 3}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=10) as response:
        if response.status != 200:
            raise RuntimeError(f"Retrieval returned HTTP {response.status}")
        return json.load(response)


def display_evidence(payload):
    print(f"Corpus revision: {payload['corpus_revision']}")
    hits = payload["hits"]
    if not hits:
        print("No evidence retrieved.")
        return
    for hit in hits:
        print(f"Rank {hit['rank']}: {hit['source']} ({hit['location']})")
        print(hit["text"])
    print("Ranking order is not a calibrated confidence estimate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--offline-demo", action="store_true")
    args = parser.parse_args()

    try:
        if args.offline_demo:
            # Fictional fixture, not a live retrieval result.
            print("Offline demo: synthetic evidence.")
            payload = {
                "corpus_revision": "synthetic-example",
                "hits": [
                    {
                        "rank": 1,
                        "source": "leave.md",
                        "location": "lines 4-6",
                        "text": "Full-time employees accrue 18 days of annual paid leave per year.",
                    }
                ],
            }
        else:
            payload = retrieve(args.question)
        display_evidence(payload)
    except HTTPError as exc:
        print(f"Retrieval failed: HTTP {exc.code}", file=sys.stderr)
        return 1
    except (URLError, TimeoutError, RuntimeError, ValueError, KeyError, TypeError):
        print("Retrieval failed: service unavailable or invalid response.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
