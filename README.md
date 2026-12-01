# LLM découpé entre pods sur OpenShift (CPU)

Servir un LLM sur OpenShift en CPU seul (4 vCPU max par pod), en le découpant entre
plusieurs pods qui coopèrent (llama.cpp RPC), avec un objectif de 60 tok/s.

- **[README-fr.md](README-fr.md)** : analyse complète, approches A à E, mesures (§10 Spark 4B
  dense, §11 petit MoE), limites.
- **[docs/architecture.md](docs/architecture.md)** : schémas de toutes les stratégies et
  architectures.
- **[bench/results/](bench/results/)** : sorties brutes de chaque mesure.
- **[docs/next-steps.md](docs/next-steps.md)** : prochaines étapes (occuper les workers qui
  attendent, autres approches, plan de mesure).

## Résultats en bref (portable, Docker, 6 CPU partagés, 128 tokens)

| Modèle | Configuration | 1 flux | 2 flux (agrégé) |
|---|---|---|---|
| Spark-X2.6-4B (dense) | pod unique 4 CPU | 6,3 | 9,8 |
| | découpé par couches, 2 workers | 4,6 | 5,9 |
| | découpé en tensoriel, 2 workers | 6,3 | 9,8 |
| | tensoriel, workers 3+1 CPU, part 3,1 | 7,1 | 9,6 |
| granite 1B-A400M (MoE) | pod unique 4 CPU | **69,6** | 75,3 |
| | 2 répliques × 2 CPU + passerelle | 43,3 | **82,9** |
| | découpages RPC (couches / tensoriel / experts) | 11,8 à 41,5 | 19,3 à 47,5 |

Conclusions :
1. Le découpage **tensoriel** fait coopérer les pods en parallèle : il supprime la perte de
   ~30 % du découpage par couches. Son vrai gain (additionner la bande passante mémoire de
   plusieurs nœuds) n'est mesurable que sur un cluster, avec un worker par nœud.
2. La part de chaque pod (`--tensor-split`) doit suivre ses CPU : sinon −30 %.
3. Un modèle qui tient dans un pod ne gagne rien à être découpé : on **réplique**.
4. Un petit MoE dépasse 60 tok/s par flux sur 4 vCPU (qualité à évaluer).

## Méthodologie

1. **Borne théorique** : en génération, chaque token relit les poids actifs ; débit max
   ≈ bande passante mémoire / taille des poids actifs (README-fr §2).
2. **Même image partout** : llama.cpp b12858 compilé avec RPC (`Containerfile`), utilisée
   en local (Docker Compose, `local/`) et sur OpenShift (`manifests/`).
3. **Une variable à la fois** : `local/compose-rpc.yaml` expose `SPLIT_MODE`,
   `TENSOR_SPLIT`, `RPC_SERVERS`, `WORKER_CPUS`, `WORKER0_CPUS`, `COORD_CPUS`, `MODEL` ;
   `local/moe/` ajoute les variantes MoE (pod unique, répliques, experts sur les workers).
4. **Protocole de mesure identique** (`bench/run-bench.sh`) : démarrage, attente de
   `/health`, vérification d'une réponse à température 0, chauffe, puis 1, 2 et 4 flux
   simultanés de 128 tokens (`bench/bench.py`, bibliothèque standard Python), mémoire par
   conteneur, arrêt. Rien d'autre ne tourne sur la machine pendant une mesure.
5. **Rapporter le budget CPU total** de chaque configuration et écarter les mesures
   faussées (surcharge CPU, ±10 % = bruit sur 3 à 4 requêtes).
6. **Vérifier la justesse**, pas seulement la vitesse (mode tensoriel expérimental) et la
   reprise après redémarrage d'un worker.

Rejouer : `bench/split-suite.sh` (Spark) et `bench/moe-suite.sh` (MoE), après avoir placé
les GGUF dans le volume Docker `llm-models` (voir README-fr §10–11). Sous Git Bash :
`export MSYS_NO_PATHCONV=1`.

## Contenu

| Chemin | Rôle |
|---|---|
| `Containerfile` | Image llama.cpp CPU portable avec `llama-server` et `ggml-rpc-server` |
| `manifests/` | OpenShift : répliques + HPA (a), RPC coordinateur + workers (b), GPU (d), Inkling (e), passerelle (f), PVC + Job de téléchargement vérifié par SHA-256 |
| `gateway/` | Passerelle Rust : routage par slots, file bornée, métriques |
| `local/` | Équivalents Docker Compose pour tester sur un poste |
| `bench/` | Bench et suites de tests |

Non vérifié : aucun objet n'a été appliqué sur un cluster OpenShift ; le décodage
spéculatif DSpark est reporté (le drafter Spark exige un fork de llama.cpp).
