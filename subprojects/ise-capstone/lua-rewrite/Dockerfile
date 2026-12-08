FROM ghcr.io/al3x3n0/kdbc-profiling-research@sha256:997f4f533b9f2a6cd3205e96dc6ed1841c5f6ef3ec858ea8949e8e1c44e82731
USER root
RUN apt-get update && apt-get install -y --no-install-recommends llvm && rm -rf /var/lib/apt/lists/*
RUN clang --version && llvm-objdump --version && llvm-objcopy --version && llvm-nm --version
