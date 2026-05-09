# syntax=docker/dockerfile:1
#
# Battlecode 2025 Chromatic Conflict — Python-bot runner image.
#
# Builds a reproducible Python 3.12 environment with the `battlecode25` Python
# engine pre-installed. The scaffold (./battlecode25-scaffold/python) is
# bind-mounted at /scaffold at runtime via docker-compose, so bot edits on the
# host are immediately visible inside the container.
#
# The replay viewer is a desktop GUI — it runs on the host OS, not in here.

FROM python:3.12-slim-bookworm

# ca-certificates is needed for HTTPS downloads from releases.battlecode.org.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates tmux \
 && rm -rf /var/lib/apt/lists/*

# Bootstrap: pip-install the engine package once, at image build time.
# Copying only run.py + properties.json keeps this layer from busting on bot edits.
WORKDIR /opt/bootstrap
COPY battlecode25-scaffold/python/run.py \
     battlecode25-scaffold/python/properties.json \
     ./

# run.py auto-detects the latest engine version and pip-installs the tarball.
# We import it as a module and call run_update(ENGINE_VER_DATA) directly so we
# skip the desktop-client download (GUI; host-side only).
RUN python -c "import run; run.load_properties(); run.run_update(run.ENGINE_VER_DATA)"

# PyTorch (CPU-only) — installed once at build time so training runs don't
# need to pip-install it on every docker compose run.
RUN pip install --no-cache-dir numpy torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir matplotlib

# Helper scripts: entrypoint syncs the engine version on first run, and
# download_client.py lets teammates pull their host-OS client from inside the
# container regardless of whether the container itself is Linux.
COPY scripts/entrypoint.sh scripts/download_client.py /opt/scripts/
RUN chmod +x /opt/scripts/entrypoint.sh

# At runtime the scaffold lives here (bind-mounted by docker-compose).
WORKDIR /scaffold

ENTRYPOINT ["/opt/scripts/entrypoint.sh"]
CMD ["bash"]
