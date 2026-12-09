#!/usr/bin/env bash
# Builds the Apptainer image container/repro.sif from container/repro.def. Building needs fakeroot or root
# privileges (e.g. a login node with fakeroot enabled, or your own machine).
set -euo pipefail
# Run from the repo root: repro.def's %files paths (pyproject.toml, poetry.lock, src, ...) are resolved
# relative to the invocation directory, not the .def file's location.
cd "$(dirname "$0")/.."

apptainer build --fakeroot container/repro.sif container/repro.def
