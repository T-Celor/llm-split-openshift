# Prochaines étapes : aller plus vite

Rien de ce document n'est encore mesuré. Chaque piste dit ce qu'elle vise, comment la tester
et ce qui reste à vérifier. Les chiffres de départ viennent de [README-fr §10–11](../README-fr.md).

## 1. Le temps mort du découpage par couches

### Le problème

En découpage par couches, un token traverse les workers **l'un après l'autre**. Avec 2 workers et
un seul flux, chaque worker attend la moitié du temps : son CPU et sa bande passante mémoire
ne servent à rien pendant que l'autre calcule. Avec N workers, chacun attend (N−1)/N du temps.

```mermaid
gantt
    title Découpage par couches, 1 flux : chaque worker attend l'autre
    dateFormat x
    axisFormat %L ms
    section Worker 0 (couches 1-18)
    token t   :a1, 0, 50
    attente   :crit, 50, 100
    token t+1 :a2, 100, 150
    attente   :crit, 150, 200
    section Worker 1 (couches 19-36)
    attente   :crit, 0, 50
    token t   :b1, 50, 100
    attente   :crit, 100, 150
    token t+1 :b2, 150, 200
```

Le worker 0 ne peut pas commencer le token t+1 tout de suite : t+1 dépend de la sortie du
token t, qui n'existe qu'à la fin de la dernière couche.

### Ce que llama.cpp fait déjà (lu dans le code, tag b12858)

- `src/llama-context.cpp` active un « pipeline parallelism » en mode `layer` quand tous les
  périphériques acceptent le calcul asynchrone et les événements. Le backend RPC les déclare
  (`ggml/src/ggml-rpc/ggml-rpc.cpp`, `caps.async = true`, `caps.events = true`). Il devrait donc
  être actif dans nos tests ; c'est à confirmer dans les journaux du coordinateur.
- Ce mécanisme recouvre les **micro-lots (ubatch) d'un même lot** : il accélère la lecture
  d'un long prompt (prefill). En génération, les flux actifs tiennent dans un seul ubatch :
  le temps mort reste. C'est cohérent avec la mesure : Spark découpé par couches donne 5,9 tok/s
  à 2 flux, contre 9,8 pour le mode tensoriel.

### Trois façons d'occuper le worker qui attend

| Travail donné au worker inactif | Accélère | Disponible | Limite |
|---|---|---|---|
| **A. Un autre flux** (pipeline entre requêtes) | le débit agrégé | à tester (`-ub` réduit) ; natif dans vLLM | ne rend pas un flux seul plus rapide |
| **B. Les tokens suivants devinés** (spéculation en pipeline) | un flux seul | recherche : PipeInfer, sur llama.cpp + MPI | code non intégré à llama.cpp |
| **C. Un morceau de la même couche** (mode tensoriel) | un flux seul | **oui, déjà en place** | 2 synchronisations par couche |

```mermaid
gantt
    title A. Deux flux décalés : plus de temps mort
    dateFormat x
    axisFormat %L ms
    section Worker 0
    flux 1, token t :0, 50
    flux 2, token t :50, 100
    flux 1, token t+1 :100, 150
    flux 2, token t+1 :150, 200
    section Worker 1
    (amorçage) :crit, 0, 50
    flux 1, token t :50, 100
    flux 2, token t :100, 150
    flux 1, token t+1 :150, 200
```

**A. Un autre flux.** Le worker 0 traite le token du flux 2 pendant que le worker 1 finit
celui du flux 1. Attention : tant que la génération est limitée par la bande passante,
regrouper les flux dans un même lot (`--parallel`) donne déjà ce gain, car une lecture des
poids sert à tous les flux du lot. Le pipeline n'apporte un gain supplémentaire qu'une fois
le lot limité par le calcul. Sur CPU, cela arrive tôt : le pod unique Spark passe de 6,3 à
9,8 tok/s entre 1 et 2 flux, soit ×1,56 et non ×2. Il y a donc un gain possible, à mesurer.

**B. Les tokens suivants devinés.** Un petit modèle (drafter) ou un n-gram propose t+1, t+2…
Le worker 0 commence t+1 deviné sans attendre la fin de t. Si la supposition est fausse, le
calcul est jeté. [PipeInfer](https://arxiv.org/abs/2407.11798) (SC24) implémente exactement
cela sur llama.cpp avec MPI ; les auteurs annoncent 1,5 à 2,15× face à une spéculation en
pipeline classique. Variante plus simple pour nous : **placer le drafter sur le premier
worker**, qui le fait tourner pendant son temps mort. Le brouillon devient gratuit. Cela suppose
une orchestration sur mesure ; c'est la suite naturelle de DSpark, reporté pour l'instant.

**C. Un morceau de la même couche.** C'est le mode tensoriel : tous les workers travaillent
sur chaque couche en même temps. Il n'y a plus de temps mort, mais chaque couche paie
2 synchronisations réseau. C'est notre configuration par défaut.

## 2. Autres approches

| Piste | Gain visé | Coût / risque |
|---|---|---|
| **Pods tensoriels sur un même gros nœud** (`podAffinity`) | La limite de 4 vCPU est par pod, pas par nœud. Sur un serveur, la bande passante par cœur est plafonnée : 4 pods × 4 vCPU sur un nœud à 8 canaux mémoire additionnent leur bande passante, avec une latence réseau de boucle locale (dizaines de µs) | Concurrence avec les autres charges du nœud ; à comparer à l'étalement sur plusieurs nœuds |
| **QoS Guaranteed + CPU Manager `static` + Topology Manager** | Supprime le bridage CFS (quota CPU) aux points de synchronisation et garde un pod sur un seul nœud NUMA | Réglage du cluster (MachineConfig / KubeletConfig), droits admin |
| **Pages mémoire de 2 Mo (hugepages)** | Moins de défauts de TLB sur plusieurs Go de poids | Réservation au niveau du nœud |
| **[distributed-llama](https://github.com/b4rtaz/distributed-llama)** | Moteur CPU conçu pour le parallélisme tensoriel sur Ethernet ; à comparer à llama.cpp RPC | 2ⁿ nœuds seulement, au plus autant de nœuds que de têtes KV ; format de modèle propre ; support de l'architecture Spark à vérifier ; code tiers à compiler |
| **vLLM CPU** | Parallélisme tensoriel documenté (un rang par nœud NUMA), regroupement continu des requêtes | Pipeline parallèle sur CPU non documenté ; pas de GGUF Q4 aussi léger ; image lourde |
| **Séparer prefill et génération** | Les longs prompts ne ralentissent plus la génération des autres flux | Deux groupes de pods, transfert du cache KV |
| **Cache de préfixe** (`--cache-reuse`, prompt système commun) | Premier token plus rapide | Gain nul sur les tokens générés |
| **Quantification plus légère** (Q4_0 réorganisé à la volée pour AVX2, IQ4_XS) | Moins d'octets lus par token | Qualité à vérifier |
| **Petit MoE plus grand** (LFM2.5-8B-A1B) | ~1 Md de paramètres actifs : vitesse proche du MoE granite, meilleure qualité | 5,2 Go ; qualité à évaluer |

## 3. Plan de mesure (à lancer plus tard)

Chaque étape réutilise `bench/run-bench.sh` et ajoute ses sorties à `bench/results/`.

| # | Test | Ce qu'on apprend | Durée estimée | Prérequis |
|---|---|---|---|---|
| 1 | Spéculation n-gram (`--spec-type`, sans drafter) contre la base, sur du code et de la prose | Le gain d'un flux seul sans modèle en plus | 30 min | aucun |
| 2 | Spark en Q4_0 et IQ4_XS contre Q4_K_M | Le gain de la quantification | 45 min | fichiers à trouver (~2,3 Go chacun) ; requantifier depuis Q4_K_M fausserait la qualité |
| 3 | LFM2.5-8B-A1B Q4_K_M, pod unique et répliques | Un MoE plus capable au-dessus de 60 tok/s ? | 45 min | 1 téléchargement (5,2 Go, SHA-256 connu) |
| 4 | Latence simulée `tc netem` 0 / 0,1 / 0,3 / 0,5 ms sur les workers en mode tensoriel | La latence au-delà de laquelle le découpage tensoriel perd | 30 min | capacité `NET_ADMIN` sur les workers, pour ce test seulement |
| 5 | Temps mort du mode `layer` : chercher « pipeline parallelism » dans les journaux, puis `-ub 1` et `-ub 2` à 2 et 4 flux | Si llama.cpp peut décaler les flux entre workers (piste A) | 30 min | aucun |
| 6 | Sur le cluster : latence pod à pod (même nœud, nœuds différents), puis tensoriel 2 et 4 workers colocalisés contre étalés | Le vrai plafond du découpage tensoriel | 1 h | accès au cluster |
| 7 | Sur le cluster : QoS Guaranteed + CPU Manager `static` contre configuration par défaut | Le coût du bridage CFS | 1 h | droits admin du cluster |
| 8 | distributed-llama sur 2 et 4 conteneurs | Un moteur tensoriel plus efficace que llama.cpp RPC ? | 2 h | accord pour compiler du code tiers ; support Spark |
| 9 | Drafter sur le worker 0 pendant son temps mort (piste B) | Un flux seul plus rapide en découpage par couches | plusieurs jours | reprise de DSpark ; développement |

Les étapes 1 à 5 tournent sur le portable, sans cluster : environ 3 heures au total.
