#!/usr/bin/env bash
# Link the TiForth checkout that this Rust TiDB adapter builds against.
#
#   tiforth/prepare.sh TIFORTH_DIR
#
# The adapter's manifests and #[path] modules name TiForth as the sibling
# directory `tiforth` next to this checkout (../tiforth). This script points
# that name at TIFORTH_DIR, so a build always uses the caller's TiForth tree.
# For TiForth's host tests the caller passes its instrumented copy (TiForth
# experiments/host-parity/host-tests/tidb/fork.py); for anything else,
# a plain checkout. Nothing in this checkout is rewritten.
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: tiforth/prepare.sh TIFORTH_DIR' >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd -P)
tiforth=$(cd "$1" && pwd -P)
for crate in tiforth-operator tiforth-expression tiforth-memory; do
    [[ -f $tiforth/crates/$crate/Cargo.toml ]] || {
        echo "$tiforth is not a TiForth tree (missing crates/$crate)" >&2; exit 1; }
done
if [[ -n $(git -C "$here" status --porcelain --untracked-files=no) ]]; then
    echo "$here has local changes; prepare a clean adapter checkout" >&2
    exit 1
fi
link="$(dirname "$here")/tiforth"
if [[ -e $link || -L $link ]]; then
    # Already the requested tree (for example the caller placed it there).
    [[ $link -ef $tiforth ]] && exit 0
    echo "$link already exists and is not $tiforth" >&2
    exit 1
fi
ln -s "$tiforth" "$link"
