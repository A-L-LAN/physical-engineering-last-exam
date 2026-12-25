#!/usr/bin/env python3

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "ple_adapter_bundle"

FILES = [
    "ple_task_adapter.py",
    "adapters/__init__.py",
    "adapters/engineering_planner.py",
    "adapters/drawing_adapter.py",
    "adapters/geometry_adapter.py",
    "adapters/routing_optimizer.py",
    "adapters/ifc_adapter.py",
    "adapters/repair_adapter.py",
]

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for relative_path in FILES:
        source = ROOT / relative_path
        destination = OUTPUT / relative_path

        if not source.is_file():
            raise FileNotFoundError(
                f"Required bundle file is missing: {source}"
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        shutil.copy2(source, destination)
        print(f"[copied] {relative_path}")

    print(f"\nBundle created at: {OUTPUT}")

if __name__ == "__main__":
    main()