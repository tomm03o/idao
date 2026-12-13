#!/usr/bin/env bash
# Boot a throw-away QEMU guest (TCG or KVM) with a BPF-LSM-enabled kernel and
# run a command inside an initramfs built from the given binaries.
#
#   run-in-vm.sh -k <vmlinuz> [-m <modules-dir>] [-b <binary>]... [-f <src>:<dst>]... -- <command...>
#
# Every binary passed with -b is copied with its shared-library closure.
# The guest's exit status is propagated (printed by init as SNT_VM_EXIT=<n>).
set -euo pipefail

KERNEL=""
BINS=()
FILES=()
MEM=${SNT_VM_MEM:-2048}
CPUS=${SNT_VM_CPUS:-2}
TIMEOUT=${SNT_VM_TIMEOUT:-900}
while [[ $# -gt 0 ]]; do
  case "$1" in
    -k) KERNEL=$2; shift 2;;
    -b) BINS+=("$2"); shift 2;;
    -f) FILES+=("$2"); shift 2;;
    --) shift; break;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[[ -n "$KERNEL" && $# -gt 0 ]] || { echo "usage: $0 -k vmlinuz [-b bin]... [-f src:dst]... -- cmd" >&2; exit 2; }

WORK=$(mktemp -d /tmp/sntvm.XXXXXX)
trap 'rm -rf "$WORK"' EXIT
ROOT=$WORK/root
mkdir -p $ROOT/{bin,sbin,lib,lib64,usr/bin,usr/lib,etc,proc,sys,dev,tmp,run,root,sys/fs/bpf}

BUSYBOX=$(command -v busybox)
cp "$BUSYBOX" $ROOT/bin/busybox
for a in $($ROOT/bin/busybox --list); do [[ $a == busybox ]] && continue; ln -sf /bin/busybox $ROOT/bin/$a 2>/dev/null || true; done

copy_with_libs() {
  local b=$1 dst=$2
  mkdir -p "$ROOT/$(dirname "$dst")"
  cp -L "$b" "$ROOT/$dst"
  ldd "$b" 2>/dev/null | awk '/=> \//{print $3} /^[ \t]*\/lib/{print $1}' | while read -r l; do
    mkdir -p "$ROOT/$(dirname "$l")"; cp -Ln "$l" "$ROOT/$l" 2>/dev/null || true
  done
}
for b in "${BINS[@]}"; do copy_with_libs "$b" "/usr/bin/$(basename "$b")"; done
for f in "${FILES[@]}"; do src=${f%%:*}; dst=${f#*:}; mkdir -p "$ROOT/$(dirname "$dst")"; cp -a "$src" "$ROOT/$dst"; done
echo "root:x:0:0:root:/root:/bin/sh" > $ROOT/etc/passwd
echo "nobody:x:65534:65534:nobody:/:/bin/sh" >> $ROOT/etc/passwd
echo "root:x:0:" > $ROOT/etc/group
echo "127.0.0.1 localhost" > $ROOT/etc/hosts

CMD=$(printf '%q ' "$@")
cat > $ROOT/init <<INIT
#!/bin/sh
export PATH=/usr/bin:/bin:/sbin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs dev /dev
mount -t tmpfs tmpfs /tmp
mount -t tmpfs tmpfs /run
mount -t bpf bpf /sys/fs/bpf
mount -t securityfs securityfs /sys/kernel/security 2>/dev/null
mkdir -p /sys/fs/cgroup && mount -t cgroup2 cgroup2 /sys/fs/cgroup
ip link set lo up
ip link set eth0 up 2>/dev/null && ip addr add 10.0.2.15/24 dev eth0 && ip route add default via 10.0.2.2
echo "SNT_VM_LSM=\$(cat /sys/kernel/security/lsm)"
cd /root
$CMD
echo "SNT_VM_EXIT=\$?"
poweroff -f
INIT
chmod +x $ROOT/init
(cd $ROOT && find . | cpio -o -H newc --quiet | gzip -1) > $WORK/initrd.gz

# SNT_VM_TPM=<swtpm unix control socket>: attach a TPM 2.0 (tpm-tis) backed by swtpm
TPMARGS=""
if [[ -n "${SNT_VM_TPM:-}" ]]; then
  TPMARGS="-chardev socket,id=chrtpm,path=$SNT_VM_TPM -tpmdev emulator,id=tpm0,chardev=chrtpm -device tpm-tis,tpmdev=tpm0"
fi
ACCEL="-accel tcg,thread=multi -cpu max"
[[ -w /dev/kvm ]] && ACCEL="-enable-kvm -cpu host"
timeout "$TIMEOUT" qemu-system-x86_64 $ACCEL -m $MEM -smp $CPUS -nographic -no-reboot \
  -kernel "$KERNEL" -initrd $WORK/initrd.gz \
  -append "console=ttyS0 quiet panic=-1 rdinit=/init lsm=landlock,lockdown,yama,bpf" \
  -netdev user,id=n0 -device virtio-net-pci,netdev=n0 $TPMARGS 2>&1 | tee $WORK/console.log | grep --line-buffered -v "^\s*$"
st=$(grep -a -o 'SNT_VM_EXIT=[0-9]*' $WORK/console.log | tail -1 | cut -d= -f2)
exit "${st:-125}"
