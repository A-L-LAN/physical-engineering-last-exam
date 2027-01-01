
#!/usr/bin/env python3

import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

REQUEST_FILE = ROOT / "batch_exchange" / "request.json"
UPLOAD_SCRIPT = ROOT / "upload_ple_request.sh"
UPLOAD_REQUEST = ROOT / "kaggle_transfer" / "request" / "request.json"
STATE_FILE = ROOT / "batch_exchange" / ".last_uploaded_request_id"

# Archive configuration
ARCHIVE_ROOT = ROOT.parent / "my-harness-request-archive"

# Set this to the current submission/configuration name.
# Can also be overridden using the PLE_RUN_NAME environment variable.
RUN_LABEL = os.environ.get("PLE_RUN_NAME", "custom-openai")

POLL_INTERVAL = 3


# ============================================================
# RUN DIRECTORY
# ============================================================

def create_run_directory():

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    safe_label = re.sub(r"[^a-zA-Z0-9_-]", "-", RUN_LABEL)

    base_name = f"{safe_label}-{timestamp}"

    run_directory = ARCHIVE_ROOT / base_name

    # Avoid collisions if multiple runs start in the same second.
    counter = 1

    while run_directory.exists():
        run_directory = ARCHIVE_ROOT / f"{base_name}-{counter:02d}"
        counter += 1

    run_directory.mkdir(parents=True, exist_ok=False)

    return run_directory


# ============================================================
# REQUEST UTILITIES
# ============================================================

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


# ============================================================
# REQUEST ARCHIVING
# ============================================================

def archive_request(request_id, run_directory):

    if not UPLOAD_REQUEST.is_file():
        raise RuntimeError(
            "Uploaded request file does not exist."
        )

    # Read the exact file submitted to the Kaggle upload directory.
    request_data = UPLOAD_REQUEST.read_bytes()

    # Verify its identity before archiving.
    try:
        archived_data = json.loads(request_data.decode("utf-8"))

    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RuntimeError("Uploaded request contains invalid JSON.")

    actual_id = archived_data.get("request_id")

    if actual_id != request_id:
        raise RuntimeError(
            f"Request ID mismatch: expected {request_id}, "
            f"found {actual_id}"
        )

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", request_id)

    # Sequential numbering plus request ID.
    existing = list(run_directory.glob("request_*.json"))
    sequence = len(existing) + 1

    destination = (
        run_directory /
        f"request_{sequence:03d}_{safe_id}.json"
    )

    # Exclusive creation: never overwrite an existing request.
    with destination.open("xb") as file:
        file.write(request_data)
        file.flush()
        os.fsync(file.fileno())

    return destination


# ============================================================
# MAIN UPLOADER
# ============================================================

def main():

    print("=" * 65)
    print("PLE CONTINUOUS REQUEST UPLOADER")
    print("=" * 65)

    print("Watching:", REQUEST_FILE)
    print("Upload script:", UPLOAD_SCRIPT)

    # Create a new directory for this uploader run.
    run_directory = create_run_directory()

    print()
    print("[run] Run name:", run_directory.name)
    print("[archive] Saving requests to:", run_directory)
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

    print()
    print("[watcher] Waiting for new requests...")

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
            print("-" * 65)
            print("[new request] Detected:", current_id)
            print("[upload] Running upload_ple_request.sh...")

            subprocess.run(
                ["bash", str(UPLOAD_SCRIPT)],
                cwd=ROOT,
                check=True,
            )

            # Verify the actual request copied for upload.
            uploaded_id = read_request_id(UPLOAD_REQUEST)

            if not uploaded_id:
                raise RuntimeError(
                    "Cannot verify the request copied "
                    "to the upload directory."
                )

            # Archive the exact uploaded request.
            archived_file = archive_request(
                uploaded_id,
                run_directory,
            )

            # Record the uploaded ID only after archiving succeeds.
            save_uploaded_id(uploaded_id)

            last_uploaded = uploaded_id

            print()
            print("[success] Dataset upload submitted.")
            print("[success] Uploaded request ID:", uploaded_id)
            print("[archive] Saved:", archived_file.name)
            print("[archive] Run directory:", run_directory.name)

            if uploaded_id != current_id:

                print(
                    "[notice] The local request changed during upload. "
                    "The newer request will be detected next."
                )

            print("-" * 65)

        except KeyboardInterrupt:

            print("\n[stopped] Request uploader stopped.")
            print("[archive] Requests preserved in:", run_directory)
            return

        except subprocess.CalledProcessError as exc:

            print("[upload error] Upload command failed:", exc)
            print("[retry] Will try again.")

        except Exception as exc:

            print("[warning]", exc)

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
