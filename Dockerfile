# syntax=docker/dockerfile:1
# La ligne ci-dessus active la syntaxe BuildKit (nécessaire pour `RUN --mount`).
#
# Construire l'image :
#   docker build -t research-gate .
#
# Lancer le workflow (PowerShell ou bash, depuis la racine du projet) :
#   docker run --rm \
#     --env-file .env \
#     -v "${PWD}/Configuration/configuration.json:/app/Configuration/configuration.json:ro" \
#     -v research-gate-data:/app/Data \
#     research-gate
#   (sous PowerShell, écrire la commande sur une ligne ou remplacer \ par `)
#
# Les workflows à lancer se choisissent dans .env (*_WORKFLOW_ACTIVATED).
#
# Les variables d'environnement sont injectées au lancement et configuration.json
# est monté : rien n'est copié dans l'image, elle ne contient donc aucun secret.
# Une variable absente prend la valeur par défaut définie dans app.py.
# Dans .env, ne pas mettre d'espaces autour de « = » : `--env-file` les refuse.


# ---------- Étape 1 : builder ----------
# Installe les dépendances et télécharge le modèle. Cette étape est jetée à la
# fin : seuls les dossiers copiés explicitement arrivent dans l'image finale.

# 3.12 = version utilisée en développement. « slim » = Debian minimale. Alpine
# est à éviter ici : PyTorch ne publie pas de paquets compatibles avec musl.
FROM python:3.12-slim AS builder

# Environnement virtuel : regroupe toutes les dépendances dans un seul dossier,
# facile à copier dans l'étape finale.
RUN python -m venv /opt/venv
# Placé en tête du PATH, le venv fournit les commandes `python` et `pip`.
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

# requirements.txt est copié seul, avant le code : tant qu'il ne change pas,
# Docker réutilise le cache et ne réinstalle pas les dépendances.
COPY requirements.txt .

# --mount=type=cache : garde les téléchargements de pip entre deux builds, sans
#   les stocker dans l'image.
# --extra-index-url : fournit la version CPU de PyTorch (2.16.0+cpu), que pip
#   préfère à la version par défaut, laquelle embarque plusieurs Go de CUDA.
# --timeout : 60 s au lieu de 15, car les gros paquets échouent sinon sur une
#   connexion lente.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
        --timeout 60 \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Le modèle d'embeddings est intégré à l'image. Sinon, il serait retéléchargé à
# chaque nouveau conteneur, et un échec ferait basculer le programme sur la
# similarité lexicale (« hashing »), moins précise.
# Le nom doit rester identique à celui utilisé dans App/Tools/arxiv_tools.py.
ENV HF_HOME=/opt/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"


# ---------- Étape 2 : image finale ----------
# Repart d'une base propre, sans les fichiers temporaires du builder.
FROM python:3.12-slim AS runtime

# PATH                    : utilise le Python du venv
# PYTHONUNBUFFERED        : affiche les logs immédiatement dans `docker logs`
# PYTHONDONTWRITEBYTECODE : n'écrit pas de fichiers .pyc dans le conteneur
# HF_HOME                 : emplacement du modèle intégré à l'image
# HF_HUB_OFFLINE          : utilise ce modèle sans contacter Hugging Face
# OUT_DIR                 : dossier des résultats, situé dans le volume ; prioritaire
#                           sur le .env, modifiable avec `docker run -e OUT_DIR=...`
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/huggingface \
    HF_HUB_OFFLINE=1 \
    OUT_DIR=/app/Data/Output

WORKDIR /app

# Crée un utilisateur sans privilèges (éviter root limite les dégâts en cas de
# faille) et le dossier Data, seul endroit où il a besoin d'écrire.
RUN useradd --uid 1000 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/Data/Output \
    && chown -R appuser:appuser /app/Data

# Copies ordonnées de la moins à la plus souvent modifiée : changer le code ne
# reconstruit que les dernières couches, très légères.
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/huggingface /opt/huggingface

# Le code est copié élément par élément, plutôt qu'avec `COPY . .`, pour ne
# jamais embarquer .env, .venv ou configuration.json par accident.
# Ces fichiers appartiennent à root : l'application ne peut pas les modifier.
COPY Configuration/config.py ./Configuration/
COPY App ./App
COPY app.py .

# Déclare Data comme volume : les résultats sont stockés hors du conteneur.
# Doit rester après le `chown`, car un volume nommé vide reprend les droits du
# dossier de l'image. Sans `-v`, Docker crée un volume anonyme, que `--rm`
# supprime avec le conteneur : utiliser un volume nommé pour garder les résultats.
VOLUME ["/app/Data"]

# Toutes les instructions suivantes, et le conteneur, s'exécutent sans root.
USER appuser

# Forme JSON (« exec ») : Python est lancé directement, sans shell, et reçoit
# les signaux d'arrêt (`docker stop`, Ctrl+C).
# Pas d'EXPOSE ni de HEALTHCHECK : c'est un traitement qui se termine, pas un serveur.
CMD ["python", "app.py"]
