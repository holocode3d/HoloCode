#!/usr/bin/env python3
"""Create a checkpoint view with portable args.json and symlinked weights."""
import argparse
import json
from pathlib import Path


def sanitize_checkpoint(source, destination):
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Checkpoint directory not found: {source}")
    if destination == source or source in destination.parents:
        raise ValueError("Destination must be outside the source checkpoint")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Destination must be new or empty: {destination}")

    args_path = source / "args.json"
    args = json.loads(args_path.read_text()) if args_path.is_file() else None
    if args is not None:
        for key in ("external_plugins", "custom_register_path"):
            if key in args:
                args[key] = []

    destination.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name == "args.json" and args is not None:
            (destination / entry.name).write_text(json.dumps(args, indent=2) + "\n")
        else:
            (destination / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original checkpoint directory")
    parser.add_argument("destination", type=Path, help="New or empty checkpoint view directory")
    args = parser.parse_args()
    sanitize_checkpoint(args.source, args.destination)


if __name__ == "__main__":
    main()
