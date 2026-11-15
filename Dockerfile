# Toolchain image. It holds no project code: the source tree is bind-mounted at
# /work and the build tree lives in a named volume at /build (see
# docker-compose.yml), so nothing compiled ever lands in the source folder.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      ninja-build \
      git \
      ca-certificates \
      curl \
      gzip \
      catch2 \
      libbenchmark-dev \
      python3 \
      python3-numpy \
      python3-pandas \
      python3-matplotlib \
 && rm -rf /var/lib/apt/lists/*

# Matplotlib needs a writable config dir when the container runs as any user.
ENV MPLCONFIGDIR=/tmp/matplotlib \
    MPLBACKEND=Agg

WORKDIR /work
