BPFTOOL ?= $(firstword $(wildcard /usr/lib/linux-tools-*/bpftool) bpftool)
CLANG ?= clang
all: sgym-trace
vmlinux.h:
	$(BPFTOOL) btf dump file /sys/kernel/btf/vmlinux format c > $@
sgym_trace.bpf.o: sgym_trace.bpf.c strace.h vmlinux.h
	$(CLANG) -g -O2 -target bpf -D__TARGET_ARCH_x86 -I. -c $< -o $@
sgym_trace.skel.h: sgym_trace.bpf.o
	$(BPFTOOL) gen skeleton $< > $@
sgym-trace: sgym_trace.c sgym_trace.skel.h strace.h
	$(CC) -O2 -Wall -Wextra -I. -o $@ sgym_trace.c -lbpf -lelf -lz
clean:
	rm -f sgym_trace.bpf.o sgym_trace.skel.h sgym-trace
.PHONY: all clean
