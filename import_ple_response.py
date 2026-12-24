#!/usr/bin/env python3

import json
import re
import shutil
import tempfile
import time
from pathlib import Path


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

DOWNLOADS = Path("/mnt/c/Users/Allan/Downloads")
REQUEST_FILE = ROOT / "batch_exchange" / "request.json"
RESPONSE_FILE = ROOT / "batch_exchange" / "response.json"

POLL_INTERVAL = 3

# Matches response.json, response (1).json, response (9).json, etc.
RESPONSE_PATTERN = re.compile(r"response(?: \(\d+\))?\.json$")


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def get_current_request_id():
    request = read_json(REQUEST_FILE)

    if not isinstance(request, dict):
        raise RuntimeError(
            f"Cannot read current request: {REQUEST_FILE}"
        )

    request_id = request.get("request_id")

    if not request_id:
        raise RuntimeError("Current request has no request_id.")

    return request_id


def valid_response(data, expected_id):
    if not isinstance(data, dict):
        return False

    if data.get("request_id") != expected_id:
        return False

    # Accept either a normal completion or a reported worker error.
    return (
        isinstance(data.get("completion"), dict)
        or isinstance(data.get("error"), str)
    )


def find_matching_responses(expected_id):
    matches = []

    for path in DOWNLOADS.iterdir():
        if not path.is_file():
            continue

        if not RESPONSE_PATTERN.fullmatch(path.name):
            continue

        data = read_json(path)

        if valid_response(data, expected_id):
            matches.append(path)

    # If duplicates exist, use the newest matching download.
    matches.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)

    return matches


def install_response(source, expected_id):
    RESPONSE_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Recheck the current request immediately before installation.
    if get_current_request_id() != expected_id:
        raise RuntimeError(
            "The current PLE request changed. Aborting the transfer."
        )

    # Avoid copying the same response repeatedly.
    existing = read_json(RESPONSE_FILE)

    if valid_response(existing, expected_id):
        print("[already installed] Current response is already present.")
        return

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=RESPONSE_FILE.parent,
            prefix=".response-",
            suffix=".tmp",
            delete=False,
        ) as temp:
            temp_path = Path(temp.name)
            with source.open("rb") as original:
                shutil.copyfileobj(original, temp)

        # Validate the copied file before replacing anything.
        copied = read_json(temp_path)

        if not valid_response(copied, expected_id):
            raise RuntimeError("Copied response failed validation.")

        # Atomic replacement: PLE never sees a partially copied response.
        if get_current_request_id() != expected_id:
            raise RuntimeError(
                "PLE request changed during transfer. Aborting."
            )

        temp_path.replace(RESPONSE_FILE)

        print()
        print("[SUCCESS] Response transferred.")
        print("Source:      ", source)
        print("Destination: ", RESPONSE_FILE)
        print("Request ID:  ", expected_id)

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


# ------------------------------------------------------------
# Main: wait for the correct downloaded response
# ------------------------------------------------------------

def main():
    print("PLE response import monitor")
    print("Downloads:", DOWNLOADS)
    print("Destination:", RESPONSE_FILE)
    print()

    if not DOWNLOADS.is_dir():
        raise RuntimeError(f"Downloads folder not found: {DOWNLOADS}")

    if not REQUEST_FILE.is_file():
        raise RuntimeError(f"Request file not found: {REQUEST_FILE}")

    last_request_id = None
    waiting_message = False

    while True:
        expected_id = get_current_request_id()

        if expected_id != last_request_id:
            last_request_id = expected_id
            waiting_message = False
            print("[request] Waiting for response ID:", expected_id)

        matches = find_matching_responses(expected_id)

        if matches:
            source = matches[0]

            print("[match] Found:", source.name)

            if len(matches) > 1:
                print("[match] Multiple matching files found; using newest.")

            install_response(source, expected_id)
            return

        if not waiting_message:
            print("[waiting] Download the Kaggle response into Downloads.")
            print("[waiting] Old or mismatched responses will be ignored.")
            waiting_message = True

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[stopped] Response monitor stopped.")
    except Exception as exc:
        raise SystemExit(f"\n[ERROR] {exc}")
