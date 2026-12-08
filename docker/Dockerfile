FROM rust:1.95.0-slim-bookworm AS build
ADD https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb /tmp/cuda.deb
RUN dpkg -i /tmp/cuda.deb && apt-get update && apt-get install -y --no-install-recommends \
    g++ make cuda-nvcc-13-0 cuda-cccl-13-0 libcublas-dev-13-0 && rm -rf /var/lib/apt/lists/*

ENV CUTLASS=/opt/cutlass PATH=/usr/local/cuda-13.0/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64
ADD https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.3.3 /tmp/cutlass.tar.gz
RUN echo 'f232806a955f91b47c005f30ad2b384ac8ab7c50bafdf25e95b821ffcbae84a8  /tmp/cutlass.tar.gz' | sha256sum -c - \
    && mkdir -p "$CUTLASS" && tar -xzf /tmp/cutlass.tar.gz --strip-components=1 -C "$CUTLASS"
ADD https://ffmpeg.org/releases/ffmpeg-7.1.3.tar.xz /tmp/ffmpeg.tar.xz
RUN echo 'f0bf043299db9e3caacb435a712fc541fbb07df613c4b893e8b77e67baf3adbe  /tmp/ffmpeg.tar.xz' | sha256sum -c - \
    && tar -xJf /tmp/ffmpeg.tar.xz -C /tmp && cd /tmp/ffmpeg-7.1.3 \
    && ./configure --disable-everything --disable-autodetect --disable-network --disable-doc --disable-x86asm \
        --enable-protocol=fd,pipe --enable-demuxer=mov,mp3,ogg,flac --enable-muxer=rawvideo,pcm_f32le \
        --enable-decoder=h264,hevc,mpeg4,av1,mp3float,flac,vorbis,opus,aac --enable-encoder=rawvideo,pcm_f32le \
        --enable-parser=h264,hevc,mpeg4video,mpegaudio,flac,opus,av1 --enable-filter=select,scale,aresample,format,aformat \
    && make -j8 ffmpeg ffprobe && cp ffmpeg ffprobe /usr/local/bin/
ADD https://codeload.github.com/NVIDIA/cudnn-frontend/tar.gz/refs/tags/v1.33.0 /tmp/frontend.tar.gz
COPY rust/build-frost.py /tmp/
ENV D1_FROST_DIR=/opt/frost
RUN echo '135a2c56c91dc6b1eca6a75369a0c8c8a3747da95c099be31b4f2a9788f91ce6  /tmp/frontend.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/frontend.tar.gz -C /tmp cudnn-frontend-1.33.0/aot/sm120/src/runtime_shim.cpp \
    && apt-get update && apt-get install -y --no-install-recommends python3-venv cuda-driver-dev-13-0 \
    && python3 -m venv /tmp/export \
    && /tmp/export/bin/pip install --no-cache-dir nvidia-cudnn-frontend==1.33.0 'nvidia-cutlass-dsl[cu13]==4.8.0' \
    && mkdir -p "$D1_FROST_DIR" \
    && ln -s "$LD_LIBRARY_PATH/stubs/libcuda.so" /tmp/libcuda.so.1 \
    && LD_LIBRARY_PATH="/tmp:$LD_LIBRARY_PATH" /tmp/export/bin/python /tmp/build-frost.py "$D1_FROST_DIR" \
    && g++ -std=c++17 -O2 -fPIC -I/usr/local/cuda-13.0/include -c /tmp/cudnn-frontend-1.33.0/aot/sm120/src/runtime_shim.cpp -o "$D1_FROST_DIR/shim.o"
WORKDIR /src
COPY rust/ ./
RUN RUSTFLAGS="-L native=$LD_LIBRARY_PATH" cargo build --release --locked --bin d1-text \
    && sh package-runtime.sh /rootfs

FROM scratch
COPY --from=build /rootfs/ /
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 18080
CMD ["/usr/local/bin/d1-text", "/models/checkpoint", "--listen", "0.0.0.0:18080"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s CMD ["/usr/local/bin/d1-text", "--health", "127.0.0.1:18080"]
