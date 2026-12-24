#!/usr/bin/env python3

import time

from import_ple_response import (
    DOWNLOADS,
    RESPONSE_FILE,
    get_current_request_id,
    find_matching_responses,
    install_response,
)

POLL_INTERVAL = 3


def main():
    print("=" * 60)
    print("PLE CONTINUOUS RESPONSE WATCHER")
    print("=" * 60)
    print("Watching:", DOWNLOADS)
    print("Destination:", RESPONSE_FILE)
    print()

    installed_id = None
    observed_id = None

    while True:
        try:
            request_id = get_current_request_id()

            if request_id != observed_id:
                observed_id = request_id
                print()
                print("[request] Current request:", request_id)
                print("[waiting] Looking for its downloaded response...")

            # Do not import the same response more than once.
            if request_id == installed_id:
                time.sleep(POLL_INTERVAL)
                continue

            matches = find_matching_responses(request_id)

            if matches:
                source = matches[0]

                print("[match] Found:", source.name)

                install_response(source, request_id)

                installed_id = request_id

                print("[ready] Waiting for PLE to generate its next request.")

        except KeyboardInterrupt:
            print("\n[stopped] Response watcher stopped.")
            return

        except Exception as exc:
            print("[warning]", exc)

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
