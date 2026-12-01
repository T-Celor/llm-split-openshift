# LLM découpé sur OpenShift CPU : Spark-X2.6-4B, DSpark, Inkling 2 Mini

Contraintes : OpenShift, CPU uniquement, 4 vCPU max par pod, RAM ajustable.
Objectif : 60 tok/s, puis DSpark, puis Inkling-2-Mini-Ora-GGUF.

Rien ici n'a été exécuté sur un cluster. Les débits du §2 sont des **estimations** ; les
§10 et §11 donnent des **mesures** sur un portable (Docker). Schémas de toutes les
architectures : [`docs/architecture.md`](docs/architecture.md). Pistes et tests à venir :
[`docs/next-steps.md`](docs/next-steps.md).

---

## 0. En une phrase

Sur des pods de 4 vCPU, **un seul flux à 60 tok/s n'est pas atteignable** (ni avec
Spark-X2.6-4B, ni avec Inkling, ni avec DSpark). **60 tok/s cumulés** (somme sur tous les
utilisateurs simultanés) est atteignable en multipliant les répliques et en activant le
batching continu (`--parallel`). Le découpage du modèle entre pods (RPC) règle un problème
de **mémoire** ; en mode tensoriel il peut aussi gagner en vitesse si chaque worker est sur
son propre nœud (non vérifié sur cluster). Un **petit MoE** (granite 1B-A400M, 400 M
paramètres actifs) atteint **~70 tok/s par flux sur 4 vCPU** en local (§11), au prix de la
qualité.

## 1. Définition de « 60 tok/s »

| Lecture | Signification | Faisable en CPU 4 vCPU ? |
|---|---|---|
| **Par flux** | un utilisateur voit 60 tokens/s s'afficher | Non. Il faut un GPU (approche D). |
| **Agrégé** | somme des tokens générés par seconde, tous clients confondus | Oui, avec N répliques (approche A). |

Dans la suite, « 60 tok/s » = **agrégé**, sauf mention contraire.

## 2. Le calcul qui borne tout

En génération (decode), chaque token relit les poids actifs depuis la RAM :

```
tok/s par flux  ≈  bande passante mémoire effective du pod  /  octets lus par token
```

Hypothèse : un pod de 4 vCPU obtient **~10 à 20 Go/s** effectifs (dépend du nœud, du NUMA,
des voisins). C'est une hypothèse, à mesurer.

| Modèle | Octets lus / token (estimation) | tok/s par flux (estimation) |
|---|---|---|
| Spark-X2.6-4B Q4_K_M (3,54 Go) | ≈ 3,5 Go (borne haute : l'embedding n'est pas relu en entier) | **~3 à 6** |
| Spark-X2.6-4B Q8_0 (4,38 Go) | ≈ 4,4 Go | ~2 à 4,5 |
| Inkling-2-Mini 2.6bpw (MoE, ~5,4 B actifs) | **≥ 1,75 Go** (5,4e9 × 2,6 / 8). Borne basse : les 12 couches bouclées 3× relisent des experts, donc plutôt 1,75 à 3 Go | ~3 à 11 |

Agrégé par pod avec `--parallel N` : les poids lus à chaque pas servent N tokens, donc le
débit total monte jusqu'à ce que les 4 vCPU deviennent la limite (calcul, plus mémoire).
Estimation prudente : **×1,5 à ×3** par rapport au flux unique, soit ~5 à 15 tok/s par pod
pour Spark-4B. Pour un MoE le gain est plus faible (des tokens différents activent des
experts différents, donc plus d'octets lus par pas).

D'où, pour 60 tok/s agrégés avec Spark-4B : **~4 à 12 pods de 4 vCPU (16 à 48 vCPU)**.
Le vrai chiffre sort de la mesure de l'étape 1 du plan (§5).

## 3. Les approches

### A. Répliques + batching continu + HPA (la voie vers 60 tok/s agrégés)

Chaque pod contient le modèle complet (3,5 Go, ça tient). Le Service répartit les requêtes,
`--parallel N` sert plusieurs requêtes par pod, le HPA ajoute des pods.

- Simple, robuste, aucun trafic entre pods.
- Le débit agrégé croît à peu près linéairement avec le nombre de pods.
- Ne rend pas un flux unique plus rapide.
- Fichiers : `manifests/a-replicas/`.

Réglages importants :
- `--threads 4` = la limite CPU, QoS **Guaranteed** (requests = limits).
- Augmenter `--parallel` coûte moins cher qu'un pod de plus, jusqu'à saturation CPU : le
  mesurer (§6) avant d'ajouter des répliques.
- `--ctx-size` est **partagé** entre les slots : `-c 16384 --parallel 4` donne 4 096 tokens
  par requête.
- `topologySpreadConstraints` pour étaler les pods sur les nœuds (ils se battent pour la
  bande passante mémoire s'ils sont sur le même socket).

### B. Un modèle découpé entre plusieurs pods (llama.cpp RPC)

C'est ce qui a été demandé dans la conversation précédente. Fonctionnement :

```
client ──HTTP──> coordinateur llama-server --rpc w0:50052,w1:50052 -ngl 99
                     │  (le fichier GGUF n'est QUE sur le coordinateur)
                     ├──TCP 50052──> rpc-worker-0 (couches 0..k)
                     └──TCP 50052──> rpc-worker-1 (couches k+1..n)
```

- Deux algorithmes, proportionnels à `--tensor-split` (ex. `1,1`) :
  - **par couches** (`--split-mode layer`, pipeline) : couches 0..k sur w0, le reste sur w1 ;
    les workers calculent **à tour de rôle** ;
  - **tensoriel** (`--split-mode tensor`, EXPÉRIMENTAL à b12858, **défaut des manifestes**) :
    chaque matrice de chaque couche est coupée entre w0 et w1, qui calculent **en même
    temps**, avec une synchronisation par le coordinateur à chaque couche. Mesuré : +37 %
    sur un flux par rapport au mode layer, au niveau d'un pod unique (§10).
  - `--tensor-split` doit suivre les CPU de chaque worker : workers 3+1 vCPU avec `1,1`
    → 4,9 tok/s, avec `3,1` → 7,1 tok/s (§10).
  - `-ot` (override-tensor) épingle des tenseurs précis sur un device (incompatible avec
    le mode tensoriel à b12858, cf. §11).
- Au démarrage, le coordinateur **envoie les poids** aux workers par le réseau. `--load-mode dio` (ex `-dio`)
  évite un blocage connu pendant ce transfert (issue #19745). Option vérifiée sur b12858.
- Par token, seules les activations traversent le réseau (quelques dizaines de Ko). En
  mode layer, pendant que w1 calcule, w0 attend : un flux est au mieux aussi rapide qu'un
  pod seul. En mode tensoriel, w0 et w1 travaillent ensemble : sur un cluster, avec chaque
  worker sur **son propre nœud** (anti-affinité obligatoire, `DoNotSchedule`), un flux
  peut dépasser la limite d'un pod de 4 vCPU, **si** la latence réseau ajoutée à chaque
  couche reste faible. À mesurer : pod unique contre 2 workers sur 2 nœuds, même bench.
- **Aucune authentification ni chiffrement** sur le protocole RPC. Le README upstream
  interdit de l'exposer sur un réseau ouvert : la NetworkPolicy fournie n'autorise que le
  coordinateur.
- Pas de sonde TCP sur les workers : `ggml-rpc-server` (ex `rpc-server`) traite un client
  à la fois, une sonde pendant une session pourrait rester bloquée et faire redémarrer le pod.
- **Si un worker redémarre, il perd ses couches.** Observé en local (§10) : le coordinateur
  plante (`ggml_abort`, « Remote RPC server crashed ») à la requête suivante, qui échoue ;
  il est relancé (politique de redémarrage) et renvoie les poids en ~15 s. Sur OpenShift,
  la sonde `/health` ne détecte rien avant cette requête.
- Fichiers : `manifests/b-rpc/`.

**Quand l'utiliser** : (1) le modèle ne tient pas dans la limite mémoire d'un pod (ex.
quota 4 Gi et Inkling à 8,45 Go) ; (2) on veut accélérer **un** flux au-delà d'un pod
4 vCPU, en mode tensoriel sur des nœuds distincts (à valider par mesure). Pour le débit
agrégé, l'approche A (répliques) reste la voie simple : le débit à 2 flux est le même
(~9,8 tok/s) découpé ou non (§10). Pour monter en charge un modèle découpé : plusieurs
groupes « 1 coordinateur + N workers » derrière la passerelle (un worker RPC ne sert
qu'un client).

### C. Décodage spéculatif : DSpark et alternatives

Principe : un petit modèle propose k tokens, le gros les vérifie en une passe. Gain quand
le gros modèle est limité par la mémoire et que les propositions sont souvent acceptées.

DSpark (DeepSeek/PKU, arXiv 2607.05147) est intégré à llama.cpp (PR #25784, b10228 ;
convertisseur PR #26452) :

```
llama-server -m cible.gguf -md drafter.gguf --spec-type draft-dspark --spec-draft-n-max N
```

| Modèle cible | Drafter disponible | Ce qu'on peut faire |
|---|---|---|
| Spark-X2.6-4B | **Oui** : `XHToken/Spark-X2.6-4B-DSpark-GGUF` (BF16, 1,25 Go). **Ne se charge pas sur b12858** (testé : `tensor 'blk.0.attn_q_norm.weight' not found`) : il faut le fork `XHToken/llama.cpp` (commit `22c0ae18`, PR amont #31295/#31372 non fusionnées), voir `Containerfile` | Image construite depuis le fork, puis `-md … --spec-type draft-dspark --spec-draft-n-max 2..7`. À défaut : spéculation n-gram sans modèle (`--spec-type`, voir `--help`) |
| Inkling-2-Mini | **Oui** : `dspark-Inkling-2-Mini-Q8_0.gguf` (404 Mo) | Ajouter `-md` + `--spec-type draft-dspark --spec-draft-n-max 2` |

Gains annoncés et limites :
- DeepSeek : +50 à 85 % ; TeleChat : ×2,67 à ×3,77 en maths/code. Ce sont des chiffres
  GPU, sur modèles denses ou gros MoE.
- La fiche Inkling elle-même mesure **~+10 % sur du code** (Apple M5) et **plus lent sur
  de la prose**, avec `n-max 2`.
- Sur CPU 4 vCPU déjà chargé par plusieurs requêtes (`--parallel`), la vérification des k
  tokens consomme du calcul qui manque aux autres requêtes. Sur un MoE, vérifier k tokens
  active plus d'experts.

Conclusion : DSpark peut améliorer la latence d'**un** flux de 0 à ~+30 % selon le contenu.
Ce n'est pas le chemin vers 60 tok/s. Le tester en A/B (§6) avant de le garder.

### D. GPU (seule voie pour 60 tok/s par flux)

Un GPU a 300 Go/s à plusieurs To/s de bande passante : Spark-4B ou Inkling dépassent
largement 60 tok/s par flux. Sur OpenShift : NVIDIA GPU Operator, puis la même image
llama.cpp en variante CUDA (`-ngl 99`), ou vLLM si le modèle y est supporté.
Fichier minimal : `manifests/d-gpu/`.

### E. Inkling-2-Mini sur un seul pod (+ DSpark)

- 26,07 B paramètres, MoE 128 experts dont 8 actifs (~5,4 B actifs), 12 couches médianes
  bouclées 3×. Chiffres de la fiche HF, non vérifiés.
- Support llama.cpp : en mainline depuis **b12406** (PR #32217, texte + vision ;
  conversion de vrais checkpoints non testée par l'auteur de la PR), corrections du masque
  d'attention et du sink flash-attention en **b12549**, scale d'experts et softcap rendus
  optionnels en PR #32429. La fiche est testée sur **b12858** : c'est la version minimale
  retenue dans le `Containerfile`.
- Mémoire : 8,45 Go (2.6bpw) + 0,64 Go mmproj + 0,4 Go drafter + KV cache. Le cache de
  pages de `mmap` est **compté dans la limite mémoire du conteneur** : prévoir
  **12 à 14 Gi** pour 32k de contexte. 2.4bpw (7,76 Go) gagne ~0,7 Go contre un peu de
  qualité (96,3 % vs 97,9 % de rétention selon la fiche).
- Débit par flux estimé ~3 à 11 tok/s (§2), potentiellement **plus rapide que Spark-4B**
  par flux car seuls ~5,4 B paramètres sont actifs. La boucle et la quantification 2,6 bits
  sont les inconnues : mesurer.
- Si la mémoire par pod est plafonnée : RPC (approche B) avec Inkling, ou `-ot` pour
  garder les experts sur un worker et l'attention sur un autre.
- Licence : Apache 2.0 + politique d'usage (AUP) de l'éditeur.
- Fichier : `manifests/e-inkling-dspark/`.

### Comparaison

| | Débit agrégé | Débit par flux | Complexité | Quand |
|---|---|---|---|---|
| A. Répliques + `--parallel` | ↑ linéaire avec les pods | = 1 pod | Faible | **Défaut** |
| B. RPC layer | ↓ (−40 % mesuré) | ↓ (−30 %) | Élevée, pas d'auth | Modèle > RAM d'un pod |
| B. RPC tensor | = (mesuré) | = en local, ↑ possible sur nœuds distincts | Élevée, expérimental | Dépasser 4 vCPU pour un flux |
| MoE petit (§11) | ↑↑ (75–83 tok/s mesurés) | ↑↑ (70 tok/s mesurés) | Faible | Si la qualité suffit |
| C. DSpark / draft | ≈ (peut baisser sous charge) | 0 à +30 % (estim.) | Faible si drafter existe | Latence d'un flux, code |
| D. GPU | ↑↑ | ↑↑ (60+ possible) | Opérateur GPU | 60 tok/s par flux |
| E. Inkling 1 pod | comme A | peut-être > Spark | Faible, 12–14 Gi | Tester la qualité/vitesse |

## 4. Points OpenShift (appliqués dans les manifestes)

- **UID arbitraire** : l'image n'écrit nulle part sauf dans des volumes (`/models`,
  `/tmp`, `HOME=/tmp`). Fichiers de l'image en groupe 0, `chmod g=u`.
- **Stockage** : un PVC RWO ne peut pas être monté par plusieurs pods sur des nœuds
  différents. Au choix : PVC **RWX** (CephFS/NFS) rempli par un Job (fourni), ou
  initContainer + `emptyDir` par pod (téléchargement à chaque démarrage, scale-up lent).
- **QoS Guaranteed** (requests = limits) et `--threads 4`.
- **Route** : annotation `haproxy.router.openshift.io/timeout` (une génération longue
  dépasse les 30 s par défaut), TLS edge.
- **HPA** : CPU par défaut. Limite : un seul flux suffit à mettre le pod à ~100 % de CPU,
  donc le HPA voit « saturé » dès qu'il y a de l'activité. Mieux : KEDA ou Prometheus
  Adapter sur les métriques de `llama-server --metrics` (ex. requêtes en attente ; noms
  exacts à lire sur `/metrics`).
- **NetworkPolicy** : port 50052 joignable uniquement depuis le coordinateur RPC ; port
  8080 depuis le routeur OpenShift et le namespace lui-même.

## 5. Plan conseillé

1. Construire l'image (`Containerfile`), déployer **A** avec **1 réplique**, Spark-X2.6-4B
   Q4_K_M, `--parallel 4`.
2. Mesurer avec `bench/bench.py` à 1, 2, 4, 8 clients simultanés. Noter le tok/s agrégé
   au point où la latence reste acceptable : c'est `D_pod`.
3. Répliques nécessaires = `ceil(60 / D_pod)`. Fixer `minReplicas` du HPA à cette valeur.
4. Déployer **E** (Inkling 2.6bpw, 14 Gi) et comparer qualité et `D_pod`. Puis A/B avec et
   sans DSpark (`--spec-draft-n-max 2`, puis 3 et 4).
5. N'utiliser **B** (RPC) que si une limite mémoire par pod empêche E.
6. Si 60 tok/s **par flux** est un vrai besoin produit : **D** (GPU).

## 6. Mesurer

```bash
# Débit brut du modèle dans un pod (decode = tg, prefill = pp)
oc exec deploy/llm-spark -- /app/llama-bench -m /models/spark-x2.6-4b-q4_k_m.gguf -t 4 -p 512 -n 128

# Débit agrégé réel via l'API, 4 clients simultanés
python3 bench/bench.py --url https://<route>/v1/chat/completions --concurrency 4 --requests 16
```

`bench.py` n'utilise que la bibliothèque standard Python et lit `usage.completion_tokens`
de chaque réponse.

## 7. Fichiers

| Fichier | Rôle |
|---|---|
| `Containerfile` | llama.cpp ≥ b12858 avec `llama-server`, `rpc-server`, `llama-bench` (`-DGGML_RPC=ON`). Aucune image officielle ne fournit `rpc-server`. |
| `manifests/common/` | PVC RWX des modèles + Job de téléchargement |
| `manifests/a-replicas/` | Deployment, Service, HPA, NetworkPolicy ; Route directe (sans passerelle) dans `route-direct/` |
| `manifests/b-rpc/` | Workers `rpc-server` (StatefulSet + Service headless), coordinateur, NetworkPolicy |
| `manifests/e-inkling-dspark/` | Inkling 2.6bpw + drafter DSpark sur un pod (mmproj/vision commenté) |
| `manifests/d-gpu/` | Variante GPU minimale |
| `bench/bench.py` | Mesure du débit agrégé |
| `gateway/` | Passerelle Rust devant A : routage par slots, file bornée, métriques (§9) |
| `manifests/f-gateway/` | Service headless des pods, Deployment/Service/Route/NetworkPolicy de la passerelle |
| `local/compose-rpc.yaml` | Test local de B : coordinateur + 2 workers RPC (§10) |
| `local/compose.yaml` | Test local de A : pod complet (± DSpark) + passerelle Rust (§10) |
| `local/moe/` | Tests MoE : pod unique / répliques + passerelle, surcharge « experts sur les workers » (§11) |
| `bench/run-bench.sh`, `bench/*-suite.sh` | Bench reproductible d'une configuration Compose ; suites Spark et MoE |
| `bench/results/` | Sorties brutes de toutes les mesures des §10 et §11 |
| `docs/architecture.md` | Schémas (Mermaid) de toutes les stratégies et architectures |
| `docs/next-steps.md` | Temps mort du découpage par couches, autres approches, plan de mesure à venir |

Avant d'appliquer :
- remplacer `REGISTRY/llama-cpp-rpc:b12858` par l'image construite ;
- les URL Spark du Job pointent sur les dépôts officiels `XHToken/…` et sont vérifiées
  par SHA-256 ; en cas de nouvelle version, mettre à jour URL et sommes ensemble ;
- en changeant de tag llama.cpp, revérifier les options avec `llama-server --help` et
  `ggml-rpc-server --help` (à b12858 : `-dio` est devenu `--load-mode dio`, `rpc-server`
  est devenu `ggml-rpc-server`).

## 8. Ce qui n'est pas vérifié

- Aucun débit n'a été mesuré **sur un nœud de cluster**. Seul un portable a été mesuré
  (§10) ; les chiffres du §2 restent des ordres de grandeur.
- Les manifestes ont été validés syntaxiquement (YAML), pas appliqués sur un cluster.
  Leur équivalent Docker Compose (`local/`) a tourné : images, options et découpage RPC
  sont donc vérifiés, pas les objets OpenShift (Route, NetworkPolicy, SCC, HPA).
- DSpark : b12858 accepte les options, mais le drafter Spark ne s'y charge pas (il faut le
  fork XHToken, non construit : reporté). Inkling + DSpark : non testé. Aucun gain mesuré.
- Le mode tensoriel entre nœuds : gain réel et coût de la synchronisation par couche.
- Récupération après redémarrage d'un worker : vérifiée en local (layer et tensor), pas sur
  OpenShift.
- La compatibilité `--mmproj` + DSpark (`-md`) dans le même serveur : la vision est donc
  commentée dans l'approche E.
- Les NetworkPolicies n'autorisent que le routeur et le namespace : pour KEDA ou
  Prometheus Adapter, ajouter une règle pour le namespace de monitoring (`/metrics`).
- La boucle de couches d'Inkling sur CPU, et son coût réel par token.
- Le découpage RPC entre **nœuds différents** (latence réseau réelle) : en local, les
  conteneurs partagent la même machine et la même bande passante mémoire.

## 9. Passerelle Rust (`gateway/`)

**Ce qu'elle fait** : elle se place entre la Route et les pods `llm-spark` de l'approche A.
- Elle envoie au plus `GATEWAY_SLOTS_PER_BACKEND` requêtes simultanées à chaque pod.
  Cette valeur doit égaler `--parallel` divisé par le nombre de répliques de la passerelle.
- Elle choisit le pod le moins chargé.
- Elle met le surplus en file d'attente bornée, puis répond 503 avec `Retry-After`.
- Le slot n'est libéré qu'à la fin du flux SSE, ou quand le client se déconnecte.
- Elle retente une fois sur un autre pod, uniquement si la connexion a échoué. Rien n'a
  alors été envoyé au pod, donc la requête ne peut pas être traitée deux fois.

**Ce qu'elle ne fait pas** : accélérer un flux. Elle améliore le débit agrégé et le
remplissage des slots, et donne à l'autoscaling un vrai signal à la place du CPU.

**Pourquoi Rust ici et pas comme moteur d'inférence** : DSpark et le support `inkling2`
sont dans llama.cpp. La prise en charge d'Inkling ou de DSpark par un moteur Rust
(mistral.rs, candle) n'a pas été vérifiée.

**Endpoints** :
- `/gateway/healthz` et `/gateway/readyz` ;
- `/gateway/metrics` : `gateway_queue_depth`, `gateway_inflight`, `gateway_slots_total`,
  `gateway_backend_inflight{backend}`, `gateway_rejected_total{reason}`, etc. ;
- tout le reste est relayé tel quel vers llama-server.

**Configuration** (variables d'environnement) :

| Variable | Défaut |
|---|---|
| `GATEWAY_BACKENDS` | (obligatoire), ex. `llm-spark-pods:8080` |
| `GATEWAY_SLOTS_PER_BACKEND` | 4 |
| `GATEWAY_MAX_QUEUE` | 64 |
| `GATEWAY_QUEUE_TIMEOUT_SECS` | 60 |
| `GATEWAY_READ_TIMEOUT_SECS` | 600 (délai d'inactivité, pas un délai total) |
| `GATEWAY_CONNECT_TIMEOUT_SECS` | 2 |
| `GATEWAY_DISCOVERY_INTERVAL_SECS` | 5 |
| `GATEWAY_DOWN_COOLDOWN_SECS` | 5 |
| `GATEWAY_MAX_BODY_BYTES` | 32 Mio |

```bash
(cd gateway && cargo test && podman build -t REGISTRY/llm-gateway:0.1.0 -f Containerfile .)
podman push REGISTRY/llm-gateway:0.1.0
oc apply -f manifests/a-replicas/          # sans la Route directe (sous-dossier route-direct/)
oc apply -f manifests/f-gateway/
oc delete route llm-spark --ignore-not-found   # si route-direct/ avait été appliquée
```

**Autoscaling sur la file** : à la place du HPA CPU, utiliser KEDA (trigger `prometheus`)
avec par exemple :

```promql
sum(gateway_inflight) + sum(gateway_queue_depth)
```

C'est la demande totale, en nombre de slots. Avec `threshold: "4"` (= `--parallel`),
KEDA vise `ceil(demande / 4)` pods. Par exemple, 18 requêtes en vol ou en file donnent
5 pods. Il faut aussi :
- activer la supervision des workloads utilisateur ;
- un ServiceMonitor sur `/gateway/metrics` ;
- ouvrir la NetworkPolicy au namespace de monitoring ;
- supprimer `hpa.yaml`, car on n'utilise pas deux autoscalers sur le même Deployment.

**Limites** :
- 1 réplique : c'est un point unique de défaillance. Avec N répliques, diviser les slots
  par N.
- Pendant un rollout, deux passerelles coexistent quelques secondes : llama-server met
  alors en file les requêtes en trop.
- Pas d'authentification : protéger avec `--api-key` côté llama-server (l'en-tête
  `Authorization` est relayé) ou en amont.
- La file n'est pas strictement FIFO.

## 10. Test local Docker (mesuré le 2026-12-01)

Portable Ryzen 5 4500U (6 cœurs, DDR4), Docker Desktop limité à 6 CPU / 10 Go.
Image `llama-cpp-rpc:b12858` construite depuis le `Containerfile` (variante CPU chargée :
haswell/AVX2). Modèle Spark-X2.6-4B Q4_K_M, 128 tokens par réponse, `bench/bench.py`.

```
docker compose -f local/compose-rpc.yaml up -d                      # B : 1 coordinateur + 2 workers, port 8082
docker compose -f local/compose.yaml --profile plain up -d          # A : 1 pod complet + passerelle, ports 8080/8081
python bench/bench.py --url http://localhost:8082/v1/chat/completions --concurrency 2 --requests 4 --max-tokens 128
```

| Configuration | CPU total | 1 flux | 2 flux (agrégé) |
|---|---|---|---|
| A : 1 conteneur × 4 CPU (modèle entier) | 4 | 6,3 tok/s | 9,8 tok/s |
| B layer : coordinateur 2 + 2 workers × 2 | 6 | 4,6 tok/s | 5,9 tok/s |
| B tensor : coordinateur 2 + 2 workers × 2 | 6 | 6,3 tok/s | 9,8 tok/s |
| B tensor : coordinateur 1 + 2 workers × 2 | 5 | 7,4 tok/s | 9,1 tok/s |
| B tensor, workers inégaux 3 + 1, `--tensor-split 1,1` | 5 | 4,9 tok/s | 6,3 tok/s |
| B tensor, workers inégaux 3 + 1, `--tensor-split 3,1` | 5 | 7,1 tok/s | 9,6 tok/s |
| B tensor, 3 workers × 2 + coordinateur 1 | 7 sur 6 | non mesurable (surcharge CPU) | |

3 à 4 requêtes par point, 128 tokens : écarts de ±10 % = bruit (7,4 contre 6,3 n'est pas
une victoire nette du découpage). Sorties brutes : `bench/results/spark-*.txt` ; rejouer :
`bench/split-suite.sh`.

Constats :
- **Le découpage fonctionne** : chaque worker garde ~la moitié des couches en RAM
  (1,5 et 1,7 Go), le coordinateur 0,7 Go ; ~2,9 Go de poids envoyés par le réseau au
  démarrage (15 s en local). Les réponses sont correctes.
- **En mode layer il est ~30 à 40 % plus lent** que le modèle entier : les workers
  calculent à tour de rôle. **En mode tensoriel, il rattrape le pod unique** : les deux
  workers calculent en même temps. Réponses vérifiées (Rome, 17 × 23 = 391, code Python).
- **Un découpage intelligent suit les CPU** : un gros worker + un petit avec une part
  égale est limité par le petit (−30 %) ; une part proportionnelle (`3,1`) récupère tout.
- En local, tous les conteneurs partagent **une seule** barrette DDR4 : le découpage ne peut
  pas montrer ici son vrai intérêt (additionner la bande passante de plusieurs nœuds).
- Mode tensoriel : avertissement `llama_params_fit is not implemented for SPLIT_MODE_TENSOR`
  (pas d'ajustement mémoire automatique ; limites fixées à la main, ~1,9 Go par worker).
- Les chiffres absolus (DDR4 de portable, CPU partagés entre conteneurs) ne valent pas
  pour un nœud de cluster ; les **rapports** entre configurations sont l'information utile.
- Le template de Spark refuse `reasoning_effort: none` (valeurs acceptées : `high`, `low`).

## 11. Petit MoE : six façons de le servir (mesuré le 2026-12-01)

Modèle : `granite-3.1-1b-a400m-instruct` Q4_K_M (bartowski, SHA-256 vérifié), 0,8 Go,
24 couches, 32 experts par couche dont 8 actifs, 400 M paramètres actifs par token.
Même portable, 128 tokens, 4 à 8 requêtes par point. Rejouer : `bench/moe-suite.sh`.

| Stratégie | CPU total | 1 flux | 2 flux (agrégé) | 4 flux (agrégé) |
|---|---|---|---|---|
| M0 pod unique (modèle entier) | 4 | **69,6** | 75,3 | 72,4 |
| M1 2 répliques × 2 CPU + passerelle Rust | 4,5 | 43,3 | **82,9** | **83,5** |
| M2 découpage par couches (2 workers × 2 + coord. 1) | 5 | 41,5 | 47,5 | 48,3 |
| M3 découpage tensoriel (2 workers × 2 + coord. 1) | 5 | 32,5 | 43,4 | 45,7 |
| M4 dense sur le coordinateur, experts sur les workers (`-ot`) | 6 | 11,8 | 19,3 | 19,5 |
| M5 idem, experts coupés en tensoriel | 6 | échec au chargement | | |

Constats :
- **Un petit MoE dépasse 60 tok/s par flux sur 4 vCPU** : il ne lit que ~0,25 Go de poids
  actifs par token. C'est la seule configuration CPU mesurée qui atteint l'objectif
  **par flux**. La qualité d'un modèle de 1,3 B est bien inférieure à Spark 4B : à juger
  sur vos cas d'usage. Un MoE plus gros (OLMoE 1B-7B, LFM2.5-8B-A1B : ~1 B actifs) serait
  le compromis suivant à mesurer.
- **Le modèle tient dans un pod : le découper ne fait que perdre.** Un token coûte ~14 ms
  de calcul ; chaque aller-retour réseau par couche pèse lourd. Le mode layer perd ~40 %,
  le tensoriel ~50 %.
- **« Dense sur le coordinateur, experts sur les workers » est la pire option** (−83 %) :
  2 allers-retours réseau par couche et par token (24 couches).
- **Pour le débit, répliquer** : 2 répliques de 2 CPU derrière la passerelle donnent le
  meilleur agrégé (83 tok/s), un pod de 4 CPU le meilleur flux unique.
- Le **parallélisme d'experts** (experts 0-15 sur un pod, 16-31 sur un autre, chaque token
  n'allant que vers le pod de ses experts) n'existe pas dans llama.cpp : on ne peut couper
  les tenseurs d'experts que par couches ou par lignes.
- M5 : `GGML_ASSERT(split_states_equal(...))` dans `ggml-backend-meta.cpp` ; à b12858 le
  mode tensoriel ne se combine pas avec `-ot`. Le coordinateur redémarre en boucle.

## Sources

- Inkling-2-Mini-Ora-GGUF : https://huggingface.co/oracomputing/Inkling-2-Mini-Ora-GGUF
- DSpark (article) : https://arxiv.org/abs/2607.05147
- llama.cpp RPC (README) : https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-1/tools/rpc/README.md
- Blocage au transfert RPC : https://github.com/ggml-org/llama.cpp/issues/19745
- Support Inkling 2 (b12406) : https://newreleases.io/project/github/ggml-org/llama.cpp/release/b12406
- Correctifs Inkling 2 (b12549) : https://newreleases.io/project/github/ggml-org/llama.cpp/release/b12549
- Images Docker llama.cpp : https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/docker.md
