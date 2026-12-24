#!/usr/bin/env bash
# Checks to run before handing work over; stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."

run() {
    echo "==> $*"
    "$@"
}

export CARGO_BUILD_JOBS="${JOBS:-4}"
(
    cd prepare
    run cargo fmt --check
    run cargo clippy --release --all-targets -- -D warnings
    run cargo test --release
)
(cd python && run uv run pytest)
echo "==> all gates passed"
