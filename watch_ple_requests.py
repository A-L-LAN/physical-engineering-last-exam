#!/usr/bin/env python3

import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent

REQUEST_FILE = ROOT / "batch_exchange" / "request.json"
UPLOAD_SCRIPT = ROOT / "upload_ple_request.sh"
UPLOAD_REQUEST = ROOT / "kaggle_transfer" / "request" / "request.json"
STATE_FILE = ROOT / "batch_exchange" / ".last_uploaded_request_id"

POLL_INTERVAL = 3


def read_request_id(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("request_id")
    except (OSError, json.JSONDecodeError):
        return None


def save_uploaded_id(request_id):
    temp = STATE_FILE.with_suffix(".tmp")
    temp.write_text(request_id + "\n", encoding="utf-8")
    temp.replace(STATE_FILE)


def main():
    print("=" * 60)
    print("PLE CONTINUOUS REQUEST UPLOADER")
    print("=" * 60)
    print("Watching:", REQUEST_FILE)
    print("Upload script:", UPLOAD_SCRIPT)
    print()

    if not UPLOAD_SCRIPT.is_file():
        raise SystemExit("ERROR: upload_ple_request.sh not found.")

    last_uploaded = (
        STATE_FILE.read_text(encoding="utf-8").strip()
        if STATE_FILE.exists()
        else None
    )

    if last_uploaded:
        print("[state] Last uploaded request:", last_uploaded)
    else:
        print("[state] No previous upload recorded.")

    while True:
        try:
            current_id = read_request_id(REQUEST_FILE)

            if not current_id:
                time.sleep(POLL_INTERVAL)
                continue

            if current_id == last_uploaded:
                time.sleep(POLL_INTERVAL)
                continue

            print()
            print("[new request] Detected:", current_id)
            print("[upload] Running upload_ple_request.sh...")

            subprocess.run(
                ["bash", str(UPLOAD_SCRIPT)],
                cwd=ROOT,
                check=True,
            )

            # Record the ID of the actual request copied into the
            # Kaggle upload directory, not an assumed current ID.
            uploaded_id = read_request_id(UPLOAD_REQUEST)

            if not uploaded_id:
                raise RuntimeError(
                    "Cannot verify the request copied to the upload directory."
                )

            save_uploaded_id(uploaded_id)
            last_uploaded = uploaded_id

            print("[success] Dataset upload submitted.")
            print("[success] Uploaded request ID:", uploaded_id)

            if uploaded_id != current_id:
                print(
                    "[notice] The local request changed during upload. "
                    "The newer request will be detected next."
                )

        except KeyboardInterrupt:
            print("\n[stopped] Request uploader stopped.")
            return

        except subprocess.CalledProcessError as exc:
            print("[upload error] Upload command failed:", exc)
            print("[retry] Will try again.")

        except Exception as exc:
            print("[warning]", exc)

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
