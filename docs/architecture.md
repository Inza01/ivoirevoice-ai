# Architecture

## Principes

Le cœur dépend du contrat `ASRBackend`, pas de Whisper, Wav2Vec2 ou d'un
framework ML. Chaque backend expose son nom, ses langues, son cycle de vie et
retourne un `TranscriptionResult` commun. `ModelRegistry` associe un nom stable
à une fabrique ; il permet d'ajouter plus tard un backend ou une langue sans
modifier l'API, l'interface ou le schéma de résultat.

```text
FastAPI /api/v1             Gradio
       |                       |
       |               ComparisonService
       |                       |
       +------ TranscriptionService
                          |
                   ModelRegistry
                          |
                     ASRBackend
                          |
          Whisper Tiny / Small / Tiny Dioula Final
```

La configuration principale vient de `configs/project.yaml`. Les variables
`IVOIREVOICE_SECTION__CHAMP` la surchargent avant validation. Les
configurations de données, modèles et expériences ne déclenchent aucun
téléchargement.

## Coexistence avec la plateforme web Phase 2

La Phase 2 ajoute progressivement une surface produit distincte sous `web/`.
Cette fondation Next.js ne remplace pas l'interface Gradio et ne constitue pas
une nouvelle implémentation ML :

```text
Legacy Demo UI                         New Web Platform
Gradio                                 Browser
   |                                      |
ComparisonService                       Next.js
   |                                      |
TranscriptionService                 typed API client
   |                                      |
ModelRegistry                         FastAPI /api/v1
   |                                      |
ASRBackend                         application services
   |                                      |
local frozen model                ASR / translation / learning ports
```

Le chemin de gauche reste l'interface de comparaison historique. Le chemin de
droite raccorde la transcription unitaire et la traduction provider-backed à
des frontières de service distinctes, avec des états honnêtes `experimental`.
L'apprentissage et la communauté restent `coming_soon`.

Frontières obligatoires :

- le navigateur et Next.js ne chargent jamais PyTorch, Transformers ou un
  checkpoint ;
- le frontend ne lit jamais le corpus, un manifeste ou un artefact privé ;
- FastAPI orchestre les services applicatifs et ne contient pas de logique ML ;
- aucune route Phase 2 n'importe `training/` ou une voie final-holdout ;
- uploads utilisateur et données ML utilisent des espaces de stockage séparés ;
- la traduction dépend du `TranslationProvider` explicite de Phase 2B ; son
  adaptateur NLLB local reste expérimental et ne doit jamais être présenté comme
  validé ;
- le code Dioula canonique reste `dyu` dans les contrats techniques.

L'intégration ASR web conserve les routes FastAPI historiques pour
compatibilité et ajoute `/api/health`, `/api/v1/languages`, `/api/v1/models`
et `/api/v1/transcriptions`. Next.js relaie uniquement cette allowlist via une
origine serveur privée. Une requête est bornée à 25 Mio et 30 secondes, écrite
sous un nom UUID dans un répertoire temporaire privé, validée par extension,
MIME, signature et décodage, puis supprimée immédiatement. Le service
sérialise `load / transcribe / unload` afin de ne garder qu'un modèle actif par
processus. Les détails sont dans le
[contrat d'intégration ASR web](asr-web-integration.md).

La traduction ajoute `/api/v1/translation-capabilities` et
`/api/v1/translations`. Le registre résout une direction exacte, puis
`TranslationService` sérialise `load / translate / unload`. La limite est de
2 000 caractères et 30 secondes. Le texte n'est pas persisté ni journalisé ;
le fournisseur local n'effectue aucun téléchargement. Les détails sont dans
[l'architecture de traduction](translation_architecture.md).

L'architecture cible, le contrat produit et les règles visuelles sont détaillés
respectivement dans [l'architecture Phase 2](phase2_architecture.md), le
[contrat de plateforme](product-specs/language-learning-platform.md) et le
[design system](design-system.md).

## Pipeline dioula

```text
corpus brut (lecture seule)
          |
      discovery
          |
 clips parser ---- suppression immédiate des paramètres audioSrc
          |
 matching WAV limité au dossier du locuteur
          |
 soundfile.info + SHA-256 en flux
          |
 manifeste provisoire ---- audit agrégé ---- proposition de split
          |
 artefacts hors Git, chemins relatifs et identifiants pseudonymisés
```

- `settings.py` valide les racines fournies uniquement par variables
  d'environnement ;
- `discovery.py` inventorie la structure et infère les dossiers de locuteurs ;
- `clips.py` conserve le texte brut, produit NFC et normalise seulement les
  espaces ;
- `matching.py` préfère le WAV converti relié par `sequence`, puis applique nom
  exact, `sentence_id` et `clip_id` ;
- `audio.py` inspecte un WAV à la fois et peut calculer son SHA-256 en flux ;
- `manifest.py` construit le CSV canonique sans split définitif ;
- `audit.py` produit les statistiques et rapports ;
- `split.py` propose des groupes de locuteurs disjoints.

La Phase 3A.1 ajoute :

- `curation.py` pour l'éligibilité, les variantes textuelles, la
  déduplication chemin/SHA-256 et la quarantaine des conflits ;
- `split_comparison.py` pour comparer les stratégies 17/2/2, 15/3/3 et la
  recherche orientée durée ;
- `recovery.py` pour une conversion ffmpeg doublement verrouillée, jamais
  exécutée implicitement.

```text
manifeste d'audit
       |
 éligibilité + variantes textuelles
       |
 déduplication audio_path
       |
 déduplication SHA-256 ---- conflits -> quarantaine
       |
 candidat unique, split vide
       |
comparaison A / B / C -> recommandation à valider humainement
```

La Phase 3A.2 ajoute `freeze.py`, qui applique l'affectation B validée, dérive
la cible MVP sans le marqueur `↘`, puis écrit un manifeste local immuable et
ses preuves de provenance.

```text
candidat unique + comparaison des splits
                 |
       stratégie B validée (15/3/3)
                 |
 conservation des textes + intonation_falling
                 |
 cible sans tons et sans ↘
                 |
 validations bloquantes (unicité, fuite, confidentialité)
                 |
 dataset dioula v0.1 local + métadonnées + rapports
```

Le validateur rouvre les sorties et les compare au candidat source, à
l'affectation des locuteurs, au hash de la configuration et aux métadonnées.
Un artefact v0.1 existant ne peut être remplacé que par un contenu strictement
identique.

## Baselines ASR dioula

La Phase 4A ajoute un backend Whisper chargé paresseusement et une chaîne
d'évaluation locale qui ne force pas de token de langue `dyu`.

```text
manifest v0.1 + métadonnées immuables
                  |
       contrôle du hash et de la gouvernance
                  |
      sélection test smoke / pilot / full
                  |
       Whisper épinglé + audio 16 kHz
                  |
 prédictions privées enregistrées progressivement
                  |
 WER / CER / locuteurs / latence / RTF
                  |
       synthèse agrégée sans transcription
```

`environment.py` décrit le runtime sans chemin personnel,
`compatibility.py` consigne les modèles retenus ou exclus, `baseline.py`
valide le split test et gère la reprise, `metrics.py` calcule les agrégats, et
`comparison.py` refuse de comparer des pilotes issus de sélections différentes.
La révision du modèle, le commit Git, l'état propre ou sale du dépôt et
l'empreinte SHA-256 des sources sont conservés avec chaque run.

Les trois niveaux sont verrouillés : six audios pour `smoke`, 150 pour
`pilot`, et le test entier uniquement avec une confirmation explicite. Les
tests unitaires injectent une pipeline factice et ne téléchargent aucun poids.

## Interface de démonstration

La Phase 5A place toute la logique hors de Gradio :

```text
Gradio Blocks
     |
ComparisonService  ---- isolement des erreurs modèle par modèle
     |
TranscriptionService ---- validation taille, durée, extension et audio_id
     |
ModelRegistry ---- fabriques paresseuses configurées en YAML
     |
ASRBackend ---- load / transcribe / unload séquentiels
     |
EvaluationService ---- normalisation, WER, CER et différences
     |
ExportService ---- JSON, CSV, TXT et aperçus temporaires anonymisés
```

`configs/ui/models.yaml` contient les deux baselines et l'entrée Tiny Dioula
Final. Le checkpoint final reste hors Git ; son emplacement est résolu
uniquement depuis `IVOIREVOICE_DIOULA_FINAL_MODEL_PATH`, et le dossier doit
s'appeler `checkpoint-002052`. Si la variable manque ou si le checkpoint est
incomplet, son échec reste isolé et les deux baselines demeurent utilisables.
La variable pilote reste réservée aux workflows historiques d'entraînement.

Le benchmark lit exclusivement les rapports JSON agrégés et sépare la
validation pilote de 600 audios du pilote historique de 150 audios. L'analyse
d'erreurs lit les prédictions privées depuis `IVOIREVOICE_ARTIFACTS_DIR` et
n'affiche qu'un identifiant anonymisé. Un aperçu audio est copié vers un
fichier temporaire au nom anonymisé, puis supprimé. Le serveur écoute sur
l'interface loopback et le partage public Gradio est explicitement désactivé.

## Frontières

- `data/` : découverte, validation et contrats des corpus ;
- `models/` : contrat, registre et backends ;
- `evaluation/` : sélections, métriques, diagnostics et comparaisons ;
- `services/` : orchestration, métriques applicatives et exports ;
- `api/` et `ui/` : adaptateurs d'entrée, sans logique ML spécifique.
- `web/` : présentation Next.js isolée, dépendant uniquement de contrats HTTP
  typés et jamais du package Python ou d'un artefact ML.

Le stockage des données, checkpoints et sorties reste hors Git.

Le corpus parallèle de Phase 2D reste derrière une racine externe unique. Le
domaine `data/translation_corpus/` valide les contrats, la provenance, les
licences, les variantes, les doublons, les revues et les splits. Un script
Gradio local est uniquement un adaptateur de saisie : il charge les paires
auditées et écrit des événements pseudonymisés, sans logique de traduction ni
appel modèle. Le gel passe par un répertoire de staging puis un renommage
atomique et initialise un reçu `SEALED`; aucune commande Phase 2D ne consomme ce
test ni n'entraîne un modèle.

## Évaluation finale one-time

La voie finale est isolée du comparateur historique :

```text
final_model_manifest + approval receipt + clean Git
                         |
              metadata-only preflight
                         |
                       SEALED
                         |
        exact confirmation + final refit model only
                         |
             EVALUATION_IN_PROGRESS
                         |
       streaming counters, no per-item persistence
                    /           \
             EVALUATED    FAILED_AFTER_ACCESS
```

`one_time_final_holdout.py` est le seul entry point officiel. Il prépare le
modèle avant la frontière d'accès, puis agrège directement les erreurs, durées,
losses et locuteurs en mémoire. Les états post-accès sont terminaux. La voie
historique à trois modèles reste bloquée avant le chargement du contexte.

L'événement officiel s'est terminé dans l'état `EVALUATED` avec
`evaluation_count=1`. Aucun composant UI ne peut réouvrir ce holdout :
l'application charge seulement le checkpoint déjà gelé pour des audios fournis
explicitement par l'utilisateur.

## Dépendances autorisées

Les dépendances inter-domaines existantes sont des invariants vérifiés par
`scripts/check_harness.py` :

```text
api        -> config, exceptions, models, services
data       -> exceptions
models     -> exceptions
evaluation -> data, exceptions, models
training   -> data, evaluation, exceptions, models
services   -> data, evaluation, exceptions, models
ui         -> exceptions, services
```

`web/` ne participe pas au graphe d'imports Python. Ses dépendances, tests et
gates restent isolés, tandis que ses contrats réseau doivent correspondre aux
schémas publics FastAPI. Ajouter un domaine Python pour la traduction,
l'apprentissage ou le stockage exige de documenter puis d'ajouter sa direction
au harness ; placer arbitrairement cette logique dans `api/` n'est pas une
solution de contournement.

Les imports internes à un domaine restent libres. Une nouvelle direction
nécessite une décision dans un plan d'exécution, une mise à jour de cette
architecture et du validateur dans le même changement. Les imports absolus et
relatifs sont contrôlés afin qu'un changement de syntaxe ne contourne pas la
frontière.
