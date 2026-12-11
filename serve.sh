#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

IMAGE=la-slides
PORT=${PORT:-4000}

# Make sure the reveal.js submodule is present
git submodule update --init --recursive

docker build -t "$IMAGE" .

echo "Serving at http://localhost:${PORT}/LA/"
docker run --rm -p "${PORT}:4000" -v "$PWD":/app "$IMAGE"
