#!/usr/bin/env bash
# Découpage du modèle dense Spark-X2.6-4B entre conteneurs (approche B, RPC llama.cpp).
set -u
cd "$(dirname "$0")/.."
R=bench/run-bench.sh; HC=http://localhost:8082/health; CC=llm-rpc-coordinator-1; F="-f local/compose-rpc.yaml"
SPLIT_MODE=layer                bash $R spark-layer2         $HC $CC $F
SPLIT_MODE=tensor               bash $R spark-tensor2        $HC $CC $F
SPLIT_MODE=tensor COORD_CPUS=1  bash $R spark-tensor2-coord1 $HC $CC $F
# 3 workers : 7 CPU demandés ; sur une machine à 6 CPU la mesure est faussée (surcharge).
SPLIT_MODE=tensor COORD_CPUS=1 TENSOR_SPLIT=1,1,1 \
  RPC_SERVERS=rpc-worker-0:50052,rpc-worker-1:50052,rpc-worker-2:50052 \
  bash $R spark-tensor3 $HC $CC $F --profile w3
# Workers inégaux (3 CPU + 1 CPU) : part égale puis part proportionnelle aux CPU.
SPLIT_MODE=tensor COORD_CPUS=1 WORKER0_CPUS=3 WORKER_CPUS=1 TENSOR_SPLIT=1,1 bash $R spark-uneven-1-1 $HC $CC $F
SPLIT_MODE=tensor COORD_CPUS=1 WORKER0_CPUS=3 WORKER_CPUS=1 TENSOR_SPLIT=3,1 bash $R spark-uneven-3-1 $HC $CC $F
