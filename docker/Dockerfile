FROM rust:1.88.0-slim-bookworm AS build
ADD https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb /tmp/cuda.deb
RUN dpkg -i /tmp/cuda.deb && apt-get update && apt-get install -y --no-install-recommends \
    g++ make cuda-nvcc-13-0 cuda-cccl-13-0 libcublas-dev-13-0 && rm -rf /var/lib/apt/lists/*

ENV CUTLASS=/opt/cutlass PATH=/usr/local/cuda-13.0/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
ADD https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.3.3 /tmp/cutlass.tar.gz
RUN echo 'f232806a955f91b47c005f30ad2b384ac8ab7c50bafdf25e95b821ffcbae84a8  /tmp/cutlass.tar.gz' | sha256sum -c - \
    && mkdir -p "$CUTLASS" && tar -xzf /tmp/cutlass.tar.gz --strip-components=1 -C "$CUTLASS"
WORKDIR /src
COPY rust/ ./
RUN RUSTFLAGS="-L native=$LD_LIBRARY_PATH" cargo build --release --locked --features native --bin d1-text \
    && sh package-runtime.sh /rootfs

FROM scratch
COPY --from=build /rootfs/ /
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 18080
CMD ["/usr/local/bin/d1-text", "/models/checkpoint", "--listen", "0.0.0.0:18080"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD ["/usr/local/bin/d1-text", "--health", "127.0.0.1:18080"]
