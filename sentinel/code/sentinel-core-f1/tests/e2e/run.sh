#!/usr/bin/env bash
# Build everything and run the end-to-end suite inside a QEMU guest whose
# kernel has BPF LSM enabled.  Usage: tests/e2e/run.sh <vmlinuz> [suite]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
KERNEL=${1:?usage: run.sh <vmlinuz> [suite.sh]}
SUITE=${2:-$HERE/suite.sh}
cargo build --release -p sentinel-agent --manifest-path "$ROOT/Cargo.toml"
mkdir -p "$ROOT/target/e2e"
gcc -O2 -Wall -Wextra -o "$ROOT/target/e2e/snt-attack" "$ROOT/tests/attacks/snt-attack.c" -lpthread
BINS=(-b "$ROOT/target/release/sentinel" -b "$ROOT/target/e2e/snt-attack")
command -v bpftool >/dev/null && BINS+=(-b "$(command -v bpftool)")
# the TSS loads its TCTI back ends with dlopen(), so ldd does not see them
for l in /usr/lib/x86_64-linux-gnu/libtss2-tcti-device.so.0 /usr/lib/x86_64-linux-gnu/libtss2-tctildr.so.0; do
  [[ -e $l ]] && BINS+=(-f "$(readlink -f "$l"):$l")
done
exec "$HERE/../vm/run-in-vm.sh" -k "$KERNEL" "${BINS[@]}" -f "$SUITE:/root/suite.sh" -- sh /root/suite.sh
