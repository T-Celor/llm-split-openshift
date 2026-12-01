# llama.cpp CPU avec llama-server, ggml-rpc-server et llama-bench.
# Les images officielles ne contiennent pas le serveur RPC : on le compile ici (-DGGML_RPC=ON).
# À b12858 le binaire s'appelle ggml-rpc-server (ex-rpc-server).
#
#   podman build -t REGISTRY/llama-cpp-rpc:b12858 -f Containerfile .
#   podman push REGISTRY/llama-cpp-rpc:b12858
#
# b12858 = version testée par l'auteur de la carte Inkling-2-Mini (support inkling2 >= b12406).

ARG UBUNTU_VERSION=24.04

FROM docker.io/library/ubuntu:${UBUNTU_VERSION} AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libssl-dev libcurl4-openssl-dev \
 && rm -rf /var/lib/apt/lists/*

# Dépôt + tag, branche ou commit complet. Le drafter DSpark de Spark-X2.6-4B exige le
# fork de l'éditeur du modèle (support pas encore fusionné en amont, PR #31295/#31372) :
#   --build-arg LLAMA_CPP_REPO=https://github.com/XHToken/llama.cpp.git \
#   --build-arg LLAMA_CPP_REF=22c0ae1871b60123c5afc008a78fe9c6fffa2858
ARG LLAMA_CPP_REPO=https://github.com/ggml-org/llama.cpp.git
ARG LLAMA_CPP_REF=b12858
WORKDIR /src
RUN git init -q . \
 && git remote add origin "${LLAMA_CPP_REPO}" \
 && git fetch -q --depth 1 origin "${LLAMA_CPP_REF}" \
 && git checkout -q FETCH_HEAD \
 && git log -1 --format='llama.cpp %H %cI'

# GGML_NATIVE=OFF + CPU_ALL_VARIANTS + BACKEND_DL : un binaire portable qui choisit
# au démarrage la variante CPU (AVX2, AVX-512, ...) du nœud où le pod atterrit.
RUN cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF \
      -DGGML_BACKEND_DL=ON \
      -DGGML_CPU_ALL_VARIANTS=ON \
      -DGGML_RPC=ON \
      -DLLAMA_BUILD_TESTS=OFF \
 && cmake --build build --config Release -j"$(nproc)"

# Le serveur RPC s'appelle ggml-rpc-server à b12858, rpc-server avant : on prend celui qui existe
# et on l'expose sous les deux noms. llama-quantize sert à requantifier un drafter (BF16 -> Q8_0).
RUN mkdir -p /out \
 && cp build/bin/llama-server build/bin/llama-bench build/bin/llama-quantize /out/ \
 && if [ -f build/bin/ggml-rpc-server ]; then cp build/bin/ggml-rpc-server /out/; \
    else cp build/bin/rpc-server /out/ggml-rpc-server; fi \
 && ln -sf ggml-rpc-server /out/rpc-server \
 && find build -name "*.so*" -exec cp -P {} /out/ \;

FROM docker.io/library/ubuntu:${UBUNTU_VERSION}
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 libssl3 libcurl4 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /out/ /app/

# OpenShift lance le conteneur avec un UID arbitraire appartenant au groupe 0.
RUN mkdir -p /models /tmp/home \
 && chgrp -R 0 /app /models /tmp/home \
 && chmod -R g=u /app /models /tmp/home

ENV LD_LIBRARY_PATH=/app \
    HOME=/tmp/home \
    LLAMA_ARG_HOST=0.0.0.0

WORKDIR /app
USER 1001
EXPOSE 8080 50052
ENTRYPOINT ["/app/llama-server"]
