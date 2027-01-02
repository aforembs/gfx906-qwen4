# gfx906-qwen4 benchmarks.  There is no engine to build yet (PLAN.md P1), only the
# kernels and the harnesses that decide whether they are worth keeping.
#
# Toolchain is pinned because gfx906 is unofficial in ROCm 7.2 (PLAN.md R5):
# the numbers in MEASUREMENTS.md were taken with the versions below.  If hipcc
# moves, re-run `make smoke` before believing any timing.
#
#   make            # all benchmarks into build/
#   make smoke      # one bounded launch per kernel, every arm against the CPU
#                   # reference.  Run this after ANY kernel edit: a wave that
#                   # never completes wedges the whole GPU (MEASUREMENTS.md R1).
#   make log        # full benchmark sweep, appended to build/r1_dot.log
HOSTCC      ?= g++
HIPCC       ?= /opt/rocm/bin/hipcc
ARCH        ?= gfx906
HIPFLAGS    ?= -O3 -Wno-deprecated-declarations -I include -I . --offload-arch=$(ARCH)

BENCHES     := r1_dot r2_moe r3_focus r5_pattern r6_layer r7_tier r8_q4k r9_arena r10_gguf r11_iq r12_q20 r13_iq3 r14_iq2 r15_iq3s r16_loader r17_dense r18_wide r19_kv r20_router r22_narrow r23_gdn r24_qsa r25_ple r26_forward r27_runner r27_quad r28_union r31_tile r32_deep r33_depth r34_tile r35_group

HEADERS     := include/gfx906-qwen4/q8.hpp include/gfx906-qwen4/q4k.hpp include/gfx906-qwen4/arena.hpp include/gfx906-qwen4/gguf.hpp include/gfx906-qwen4/iq.hpp include/gfx906-qwen4/q20.hpp include/gfx906-qwen4/iq3xxs.hpp include/gfx906-qwen4/iq2xxs.hpp include/gfx906-qwen4/iq3s.hpp include/gfx906-qwen4/iq2xs.hpp include/gfx906-qwen4/iq2s.hpp include/gfx906-qwen4/iq1m.hpp include/gfx906-qwen4/iq1s_grid.h include/gfx906-qwen4/loader.hpp include/gfx906-qwen4/ctx.hpp include/gfx906-qwen4/gdn.hpp include/gfx906-qwen4/hc.hpp include/gfx906-qwen4/attn.hpp include/gfx906-qwen4/qsa.hpp include/gfx906-qwen4/ple.hpp include/gfx906-qwen4/quant.hpp include/gfx906-qwen4/f32.hpp include/gfx906-qwen4/tokenizer.hpp include/gfx906-qwen4/chat.hpp

# The second implementation for R33's decoder cross-check: llama.cpp's own ggml-quants.c, compiled
# as-is and linked into r17_dense (bench/ggml_ref.c is the shim that stubs the three ggml.c
# utilities the quantisers need).  Set LLAMACPP=... if the tree lives elsewhere; if it is missing,
# r17 still builds and reports its decoder arm as unchecked rather than trusting one decoder.
LLAMACPP    ?= $(HOME)/Sw/llama.cpp
GGML_SRC    := $(LLAMACPP)/ggml/src/ggml-quants.c
REF_OBJS    := $(if $(wildcard $(GGML_SRC)),build/ggml_quants.o build/ggml_ref.o)

.PHONY: all smoke log clean versions
all: $(addprefix build/,$(BENCHES)) build/gfx906-qwen4-tokenize build/chat_test

build/%: bench/%.hip kernels/q8_gemv.hip kernels/layer.hip $(HEADERS)
	@mkdir -p build
	$(HIPCC) $(HIPFLAGS) $< -o $@

build/r17_dense: bench/r17_dense.hip kernels/q8_gemv.hip $(HEADERS) $(REF_OBJS)
	@mkdir -p build
	$(HIPCC) $(HIPFLAGS) $< -x none $(REF_OBJS) -lpthread -o $@

# Both are C (ggml-quants.c is C99, and the shim must keep C linkage): compile them with the C
# compiler, not $(HOSTCC), which is hipcc's host compiler g++.
# The tokenizer is host-only (no HIP): a tool, not a bench, so it can be the reference side of a
# diff against llama.cpp's llama-tokenize (tools/tok_diff.py).
build/gfx906-qwen4-tokenize: tools/tokenize.cpp include/gfx906-qwen4/tokenizer.hpp include/gfx906-qwen4/gguf.hpp include/gfx906-qwen4/unicode_class.hpp
	@mkdir -p build
	$(HOSTCC) -O2 -std=c++17 -I include -I . $< -o $@

build/chat_test: tools/chat_test.cpp include/gfx906-qwen4/chat.hpp
	@mkdir -p build
	$(HOSTCC) -O2 -std=c++17 -I include -I . $< -o $@

build/ggml_quants.o: $(GGML_SRC)
	@mkdir -p build
	$(CC) -O2 -x c -c $< -I $(LLAMACPP)/ggml/include -I $(LLAMACPP)/ggml/src -o $@

build/ggml_ref.o: bench/ggml_ref.c
	@mkdir -p build
	$(CC) -O2 -x c -c $< -I $(LLAMACPP)/ggml/include -I $(LLAMACPP)/ggml/src -o $@

smoke: build/r1_dot
	./build/r1_dot --smoke

log: build/r1_dot
	./build/r1_dot 2>&1 | tee build/r1_dot.log

versions:
	@echo "hipcc: $$($(HIPCC) --version | head -1)"
	@echo "arch : $(ARCH)"
	@echo "flags: $(HIPFLAGS)"

clean:
	rm -f $(addprefix build/,$(BENCHES)) build/gfx906-qwen4-tokenize build/chat_test build/ggml_quants.o build/ggml_ref.o
