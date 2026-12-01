#!/usr/bin/env bash
# Six façons de servir / découper un petit MoE (granite-3.1-1b-a400m, 32 experts dont 8 actifs).
# Prérequis : le GGUF dans le volume llm-models (voir README-fr.md §11).
set -u
cd "$(dirname "$0")/.."
R=bench/run-bench.sh
export MODEL=${MODEL:-/models/granite-moe-1b-a400m-q4_k_m.gguf}
RPC="-f local/compose-rpc.yaml"; EXP="-f local/compose-rpc.yaml -f local/moe/experts-on-workers.yaml"
HC=http://localhost:8082/health; CC=llm-rpc-coordinator-1
bash $R moe-m0-single   $HC llm-moe-single-1 -f local/moe/compose-replicas.yaml --profile single
bash $R moe-m1-replicas http://localhost:8082/gateway/readyz llm-moe-replica-0-1 -f local/moe/compose-replicas.yaml --profile replicas
SPLIT_MODE=layer  COORD_CPUS=1 bash $R moe-m2-layer  $HC $CC $RPC
SPLIT_MODE=tensor COORD_CPUS=1 bash $R moe-m3-tensor $HC $CC $RPC
SPLIT_MODE=layer  COORD_CPUS=2 bash $R moe-m4-experts-layer  $HC $CC $EXP
SPLIT_MODE=tensor COORD_CPUS=2 bash $R moe-m5-experts-tensor $HC $CC $EXP
