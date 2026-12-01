# Architecture des stratégies de service LLM

Ce document décrit les architectures déployables pour servir un modèle GGUF avec llama.cpp
sur OpenShift (CPU uniquement, 4 vCPU max par pod). Chaque section correspond à une stratégie
présente dans le dépôt : manifestes (`manifests/`), passerelle (`gateway/`), tests locaux
Docker (`local/`) et benchs (`bench/`).

Les débits marqués **mesuré** proviennent d'un test local Docker sur portable (voir §L). Ils ne
sont pas des mesures sur un nœud de cluster. Les débits sans mention de mesure ne sont pas
validés.

## Table des matières

- [0. Vue d'ensemble](#0-vue-densemble)
- [A. Répliques complètes et HPA](#a-répliques-complètes-et-hpa)
- [B1. Découpage par couches (RPC)](#b1-découpage-par-couches-rpc)
- [B2. Découpage tensoriel (expérimental)](#b2-découpage-tensoriel-expérimental)
- [B3. Découpage inégal](#b3-découpage-inégal)
- [B4. Montée en charge du découpage](#b4-montée-en-charge-du-découpage)
- [M. Modèles MoE (granite-3.1-1b-a400m)](#m-modèles-moe-granite-31-1b-a400m)
- [C. Décodage spéculatif DSpark (reporté)](#c-décodage-spéculatif-dspark-reporté)
- [D. GPU](#d-gpu)
- [E. Inkling-2-Mini sur un pod (+ DSpark)](#e-inkling-2-mini-sur-un-pod--dspark)
- [L. Environnement de test local Docker](#l-environnement-de-test-local-docker)

---

## 0. Vue d'ensemble

```mermaid
flowchart TB
  client["Client HTTP"] --> route["Route OpenShift TLS edge"]
  route --> gw["llm-gateway Rust"]
  gw --> svc["Service headless llm-spark-pods"]
  svc --> p1["Pod llm-spark 1"]
  svc --> pn["Pod llm-spark N"]
  job["Job llm-model-download"] --> pvc[("PVC llm-models RWX")]
  pvc -.->|lecture seule| p1
  pvc -.->|lecture seule| pn
```

Le PVC `llm-models` (RWX) contient les GGUF. Le Job `llm-model-download` le remplit une fois.
Les pods le montent en lecture seule. La stratégie **A** (répliques) est le chemin par défaut :
la passerelle se place devant les pods. Les stratégies **B** (découpage RPC), **E** (Inkling)
et **D** (GPU) sont des variantes qui remplacent ou complètent ce schéma, comme décrit dans
les sections suivantes.

---

## A. Répliques complètes et HPA

Fichiers : `manifests/a-replicas/` et `manifests/f-gateway/`.

```mermaid
flowchart LR
  client["Client"] --> route["Route llm-gateway"]
  route --> gw["llm-gateway 1 replique"]
  gw --> svc["Service headless llm-spark-pods"]
  svc --> p1["llm-spark pod 1 4 vCPU 6Gi"]
  svc --> p2["llm-spark pod 2 4 vCPU 6Gi"]
  svc --> pn["llm-spark pod N 4 vCPU 6Gi"]
  hpa["HPA CPU 1 a 12"] -.->|met à l'échelle| p1
  np["NetworkPolicy port 8080"] -.->|autorise| gw
```

Chaque pod `llm-spark` contient le modèle complet (Spark-X2.6-4B Q4_K_M) et lance
`llama-server` avec `--parallel 4`. Le HPA ajuste le nombre de pods entre 1 et 12 sur l'usage
CPU (cible 70 %). La NetworkPolicy n'ouvre le port 8080 qu'au routeur OpenShift et aux pods du
namespace. La passerelle choisit le pod le moins chargé et met le surplus en file.

**Route directe sans passerelle** (`manifests/a-replicas/route-direct/`) : cette Route envoie le
trafic directement vers le Service `llm-spark`. Elle ne doit **pas** être appliquée avec la
passerelle, car le trafic qui la contourne échappe au plafond de slots et fausse
`gateway_queue_depth`.

---

## B1. Découpage par couches (RPC)

Fichiers : `manifests/b-rpc/`.

```mermaid
flowchart LR
  client["Client HTTP"] --> coord["llm-rpc-coordinator llama-server API 8080"]
  coord -->|TCP 50052| w0["rpc-worker-0 couches 0 a k"]
  coord -->|TCP 50052| w1["rpc-worker-1 couches k plus 1 a n"]
```

```mermaid
sequenceDiagram
  participant C as Coordinateur
  participant W0 as rpc-worker-0
  participant W1 as rpc-worker-1
  Note over C,W1: Au demarrage le coordinateur envoie environ 2,9 Go de poids aux workers
  C->>W0: activations (couches 0 a k)
  W0-->>C: resultat
  C->>W1: activations (couches k plus 1 a n)
  W1-->>C: resultat, token suivant
```

Le coordinateur lit le GGUF, expose l'API OpenAI et répartit les couches selon
`--split-mode layer --tensor-split 1,1`. Les workers ne lisent aucun fichier : ils gardent
leurs couches en RAM. Par token, seules les activations traversent le réseau, mais les workers
calculent **à tour de rôle** : c'est un gain de mémoire, pas de vitesse. La NetworkPolicy
n'autorise que le coordinateur à joindre le port 50052, car le protocole RPC n'a ni
authentification ni chiffrement. Si un worker redémarre, il perd ses couches et le coordinateur
doit être relancé.

Mesures locales (Spark-X2.6-4B, 6 CPU partagés, voir §L) :

| Configuration | 1 flux (tok/s) | 2 flux agrégé (tok/s) |
|---|---|---|
| Pod unique 4 CPU (référence) | 6,26 | 9,77 |
| Couches, 2 workers | 4,56 | 5,88 |

---

## B2. Découpage tensoriel (expérimental)

Mode `--split-mode tensor` : **expérimental**. Chaque matrice de poids de chaque couche est
coupée entre worker-0 et worker-1. Les deux workers calculent en même temps, puis le
coordinateur synchronise les résultats partiels à chaque couche, ce qui fait plusieurs
allers-retours RPC par couche et par token.

```mermaid
sequenceDiagram
  participant C as Coordinateur
  participant W0 as rpc-worker-0
  participant W1 as rpc-worker-1
  loop Pour chaque couche
    C->>W0: moitie des matrices
    C->>W1: autre moitie des matrices
    par Calcul parallele
      W0->>W0: produit partiel
    and
      W1->>W1: produit partiel
    end
    W0-->>C: resultat partiel
    W1-->>C: resultat partiel
    Note over C: synchronisation de la couche
  end
```

Les workers doivent être sur des **nœuds différents** pour gagner en bande passante mémoire.
`manifests/b-rpc/rpc-workers.yaml` l'impose (`topologySpreadConstraints` en
`DoNotSchedule` sur `kubernetes.io/hostname`) : sans assez de nœuds, un worker reste en
attente plutôt que de partager un nœud.

Mesures locales (Spark-X2.6-4B, 2 workers, même machine, donc même bande passante) :

| Configuration | 1 flux (tok/s) | 2 flux agrégé (tok/s) |
|---|---|---|
| Tensoriel, 2 workers | 6,25 | 9,81 |
| Tensoriel, coordinateur 1 CPU | 7,41 | 9,08 |
| Tensoriel, 3 workers | non mesurable | non mesurable |

Le test à 3 workers demande 7 CPU sur une machine de 6 : il n'est pas interprétable.

---

## B3. Découpage inégal

Quand les workers n'ont pas la même puissance, `--tensor-split` règle la part de chaque
worker. Exemple : worker-0 à 3 vCPU, worker-1 à 1 vCPU, `--tensor-split 3,1`. La part de
couches ou de tenseurs suit alors la proportion des CPU.

```mermaid
flowchart LR
  coord["Coordinateur --tensor-split 3,1"] --> w0["rpc-worker-0 3 vCPU 75 pour cent"]
  coord --> w1["rpc-worker-1 1 vCPU 25 pour cent"]
```

Mesures locales (Spark-X2.6-4B, mode tensoriel, coordinateur 1 CPU) :

| Configuration | 1 flux (tok/s) | 2 flux agrégé (tok/s) |
|---|---|---|
| CPU 3 + 1, `--tensor-split 1,1` | 4,91 | 6,33 |
| CPU 3 + 1, `--tensor-split 3,1` | 7,05 | 9,55 |

Répartir selon les CPU (3,1) est nettement meilleur que 1,1 dans ces mesures.

---

## B4. Montée en charge du découpage

Plusieurs groupes indépendants, chacun composé d'un coordinateur et de deux workers, peuvent
se trouver derrière la passerelle. Chaque worker RPC n'accepte qu'un seul client : il faut donc
un coordinateur par groupe.

```mermaid
flowchart LR
  client["Client"] --> gw["llm-gateway"]
  gw --> c1["Coordinateur groupe 1"]
  gw --> c2["Coordinateur groupe 2"]
  c1 --> a0["worker 0 groupe 1"]
  c1 --> a1["worker 1 groupe 1"]
  c2 --> b0["worker 0 groupe 2"]
  c2 --> b1["worker 1 groupe 2"]
```

Le débit agrégé suit le nombre de groupes, mais chaque groupe reste plus lent qu'un pod seul
(voir B1). Cette stratégie n'est **pas testée** : la passerelle découvre aujourd'hui des pods
via le Service headless `llm-spark-pods`, et son routage vers des coordinateurs de groupe reste
à vérifier.

---

## M. Modèles MoE (granite-3.1-1b-a400m)

Modèle de test : granite-3.1-1b-a400m (24 couches, 32 experts par couche, 8 actifs par token).
Fichiers : `local/moe/`. Les schémas suivants décrivent les configurations testées en local.

**Limite de llama.cpp** : la vraie parallélisation par experts (experts 0 à 15 sur un pod,
16 à 31 sur un autre, avec routage des tokens vers le pod qui porte l'expert choisi) n'est
**pas disponible**. On ne dispose que de découpages par couches ou par tenseurs des tenseurs
d'experts.

### M0. Pod unique

```mermaid
flowchart LR
  client["Client"] --> pod["Pod unique modele entier 4 vCPU"]
```

### M1. Répliques derrière la passerelle

```mermaid
flowchart LR
  client["Client"] --> gw["llm-gateway"]
  gw --> r0["Replique 0 2 vCPU"]
  gw --> r1["Replique 1 2 vCPU"]
```

### M2. MoE par couches

Les experts suivent leur couche : les couches 0 à 11 sont sur worker-0, 12 à 23 sur worker-1.

```mermaid
flowchart LR
  client["Client"] --> coord["Coordinateur 1 vCPU"]
  coord -->|couches 0 a 11| w0["worker 0 2 vCPU"]
  coord -->|couches 12 a 23| w1["worker 1 2 vCPU"]
```

### M3. MoE tensoriel

Chaque tenseur est coupé entre les deux workers, qui calculent en parallèle. Le coordinateur
synchronise à chaque couche, comme en B2.

```mermaid
flowchart LR
  client["Client"] --> coord["Coordinateur 1 vCPU"]
  coord --> w0["worker 0 2 vCPU moitie des tenseurs"]
  coord --> w1["worker 1 2 vCPU moitie des tenseurs"]
```

### M4. Dense sur le coordinateur, experts sur les workers

Override `blk\.[0-9]+\.(attn_.*|ffn_norm|ffn_gate_inp)\.=CPU` : l'attention et le routeur
restent sur le coordinateur, les tenseurs d'experts `ffn_*_exps` partent sur les workers.

```mermaid
sequenceDiagram
  participant C as Coordinateur attention et routeur
  participant W0 as worker 0 experts couches 0 a 11
  participant W1 as worker 1 experts couches 12 a 23
  loop Pour chaque couche
    C->>C: attention et routeur
    C->>W0: calcul des experts (couches 0 a 11)
    W0-->>C: resultat
    C->>W1: calcul des experts (couches 12 a 23)
    W1-->>C: resultat
  end
```

Chaque couche suppose un aller-retour coordinateur vers worker puis retour vers le
coordinateur, donc le coût réseau et les synchronisations s'additionnent avec la profondeur.

### M5. Experts répartis entre les deux workers (mode tensoriel)

Même override que M4, mais chaque tenseur d'experts est coupé entre worker-0 et worker-1
(`SPLIT_MODE=tensor`).

```mermaid
flowchart LR
  coord["Coordinateur attention et routeur"] --> w0["worker 0 moitie des experts"]
  coord --> w1["worker 1 moitie des experts"]
```

### Mesures MoE (granite-3.1-1b-a400m, 128 tokens, tok/s agrégé)

| Configuration | 1 flux | 2 flux | 4 flux |
|---|---|---|---|
| M0 pod unique 4 CPU | 69,6 | 75,3 | 72,4 |
| M1 2 répliques x 2 CPU + passerelle | 43,3 | 82,9 | 83,5 |
| M2 couches, 2 workers x 2 CPU + coordinateur 1 CPU | 41,5 | 47,5 | 48,3 |
| M3 tensoriel | 32,5 | 43,4 | 45,7 |
| M4 dense sur coordinateur (2 CPU), experts sur workers | 11,8 | 19,3 | 19,5 |
| M5 experts en mode tensoriel | échec au chargement | échec | échec |

M5 plante au chargement : `GGML_ASSERT split_states_equal` dans `ggml-backend-meta.cpp`. Le mode
tensoriel est incompatible avec les surcharges `-ot` (override-tensor) dans cette version.

Lecture : en local, le modèle entier sur un pod (M0) est le plus rapide. Les découpages (M2 à
M4) sont plus lents, et M4 l'est nettement. M1 est meilleur que M0 à 2 flux et plus, car deux
répliques parallélisent mieux que les 4 CPU d'un seul conteneur.

---

## C. Décodage spéculatif DSpark (reporté)

Principe : un petit modèle (le drafter) propose jusqu'à k tokens dans le même pod, puis le
modèle cible les vérifie en une seule passe. Pas encore testé.

```mermaid
sequenceDiagram
  participant D as Drafter dans le pod
  participant T as Modele cible
  loop Par cycle
    D->>D: propose jusqu'a k tokens
    D->>T: tokens proposes
    T->>T: verification en une passe
    T-->>D: tokens acceptes
  end
```

Le drafter Spark nécessite le fork XHToken de llama.cpp, qui n'est pas encore construit : le
binaire b12858 ne charge pas ce drafter. Aucun gain n'a été mesuré. Tant que le fork n'est pas
construit, on peut seulement tester la spéculation sans modèle (n-gram) si la version le
permet (`llama-server --help`).

---

## D. GPU

Fichiers : `manifests/d-gpu/`. Un seul pod demande `nvidia.com/gpu: 1`, avec l'image serveur
CUDA et `-ngl 99`. Il nécessite le NVIDIA GPU Operator sur le cluster. C'est la seule voie
identifiée pour un débit par flux élevé. Le tag d'image doit être vérifié avant déploiement.

```mermaid
flowchart LR
  client["Client"] --> route["Route"]
  route --> pod["Pod llm-spark-gpu"]
  pod --> gpu["GPU nvidia.com/gpu 1"]
```

---

## E. Inkling-2-Mini sur un pod (+ DSpark)

Fichiers : `manifests/e-inkling-dspark/`. Modèle MoE de 26 milliards de paramètres (environ
5,4 milliards actifs), quantifié 2.6 bits, sur un seul pod de 4 vCPU et 14 Gi de mémoire. Le
drafter DSpark (Q8_0) est dans le même pod, avec `--spec-draft-n-max 2`. La vision (`--mmproj`)
est commentée, car sa compatibilité avec DSpark reste à vérifier.

```mermaid
flowchart LR
  client["Client"] --> svc["Service llm-inkling"]
  svc --> pod["Pod llm-inkling 4 vCPU 14Gi"]
  pod --> target["Modele Inkling 2.6bpw"]
  pod --> drafter["Drafter DSpark Q8_0"]
```

Le débit par flux n'a pas été mesuré. Inkling + DSpark n'a pas été testé.

---

## L. Environnement de test local Docker

Matériel : portable Ryzen 5 4500U (6 cœurs, DDR4), Docker Desktop limité à 6 CPU et 10 Go.
Image `local/llama-cpp-rpc:b12858` construite depuis le `Containerfile`. Les chiffres ci-dessous
sont relatifs à cette machine : seuls les rapports entre configurations sont utiles.

Fichiers :

- `local/compose.yaml` : pod complet (± DSpark) et passerelle, profils `plain` et `dspark`.
- `local/compose-rpc.yaml` : coordinateur (port 8082) et `rpc-worker-0` et `rpc-worker-1`, plus
  `rpc-worker-2` avec le profil `w3`. Variables : `SPLIT_MODE`, `TENSOR_SPLIT`, `RPC_SERVERS`,
  `WORKER_CPUS`, `WORKER0_CPUS`, `COORD_CPUS`, `MODEL`.
- `local/moe/experts-on-workers.yaml` : surcharge `-ot` de M4 et M5.
- `local/moe/compose-replicas.yaml` : profils `single` (M0) et `replicas` (M1, passerelle sur le
  port 8082).
- `bench/run-bench.sh` : lance une configuration, attend sa disponibilité, mesure 1, 2 et 4 flux
  (128 tokens) puis arrête tout. Les résultats vont dans `bench/results/`.

Tous les conteneurs sont durcis : système de fichiers en lecture seule, `cap_drop: ALL`,
utilisateur non root (uid 1001).

Mesures Spark-X2.6-4B (récapitulatif des sections B) :

| Configuration | 1 flux | 2 flux agrégé |
|---|---|---|
| Pod unique 4 CPU | 6,26 | 9,77 |
| Couches, 2 workers | 4,56 | 5,88 |
| Tensoriel, 2 workers | 6,25 | 9,81 |
| Tensoriel, coordinateur 1 CPU | 7,41 | 9,08 |
| Tensoriel, CPU 3+1, `--tensor-split 1,1` | 4,91 | 6,33 |
| Tensoriel, CPU 3+1, `--tensor-split 3,1` | 7,05 | 9,55 |
| Tensoriel, 3 workers | non mesurable (7 CPU sur 6) | non mesurable |

Remarque : les mesures du tableau récapitulatif et des sections B viennent des mêmes essais ; les
mêmes chiffres apparaissent donc deux fois, volontairement.
