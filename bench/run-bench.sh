#!/usr/bin/env bash
# Lance une configuration Docker Compose, attend qu'elle réponde, vérifie une réponse,
# mesure 1, 2 et 4 flux simultanés (128 tokens) puis arrête tout.
#
#   bench/run-bench.sh LABEL URL_SANTE CONTENEUR_LOGS <arguments docker compose...>
#
# Exemple (découpage tensoriel sur 2 workers) :
#   SPLIT_MODE=tensor COORD_CPUS=1 bench/run-bench.sh tensor2 \
#     http://localhost:8082/health llm-rpc-coordinator-1 -f local/compose-rpc.yaml
#
# Résultats : bench/results/LABEL.txt. Sous Git Bash (Windows) : export MSYS_NO_PATHCONV=1.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
L="$1"; H="$2"; LC="$3"; shift 3
mkdir -p "$ROOT/bench/results"; OUT="$ROOT/bench/results/$L.txt"; : > "$OUT"
PY="${PYTHON:-python3}"; command -v "$PY" >/dev/null || PY=python
cd "$ROOT"; C="docker compose $*"
$C down -t 5 >/dev/null 2>&1
t0=$(date +%s)
$C up -d >>"$OUT" 2>&1 || { echo "up failed" | tee -a "$OUT"; $C down -t 5 >/dev/null 2>&1; exit 1; }
ok=0; for _ in $(seq 1 90); do curl -fsS -m 3 "$H" >/dev/null 2>&1 && { ok=1; break; }; sleep 3; done
echo "ready=$ok after $(( $(date +%s)-t0 ))s" | tee -a "$OUT"
# Où sont allés les poids (CPU du coordinateur / RPC0 / RPC1...).
docker logs "$LC" 2>&1 | grep -E "model buffer size|error|abort" | head -20 >> "$OUT"
if [ "$ok" != 1 ]; then docker logs --tail 30 "$LC" >> "$OUT" 2>&1; $C down -t 5 >/dev/null 2>&1; exit 1; fi
U="${H%/*}"; U="${U%/gateway}/v1/chat/completions"
echo "### check" >> "$OUT"
curl -s -m 300 "$U" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Quelle est la capitale de l Italie ? Reponds en une phrase."}],"max_tokens":60,"temperature":0}' \
  | "$PY" -I -c "import sys,json;print(json.load(sys.stdin)['choices'][0]['message']['content'])" >> "$OUT" 2>&1
"$PY" -I bench/bench.py --url "$U" --concurrency 1 --requests 1 --max-tokens 32 >/dev/null 2>&1   # chauffe
for cn in "1 4" "2 6" "4 8"; do set -- $cn
  echo "### $L c=$1 n=$2" >> "$OUT"
  "$PY" -I bench/bench.py --url "$U" --concurrency "$1" --requests "$2" --max-tokens 128 >> "$OUT" 2>&1
done
docker stats --no-stream --format '{{.Name}} {{.CPUPerc}} {{.MemUsage}}' >> "$OUT"
$C down -t 5 >/dev/null 2>&1
echo done >> "$OUT"
