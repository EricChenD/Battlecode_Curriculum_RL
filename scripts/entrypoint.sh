#!/bin/sh
# Container entrypoint: on first run, sync the engine version file from the
# image (where the engine was pip-installed at build time) to the scaffold
# (bind-mounted from host). Without this, run.py's version check reports a
# mismatch on every fresh clone and refuses to start a game.
set -e

if [ -s /opt/bootstrap/engine_version.txt ] && [ ! -s /scaffold/engine_version.txt ]; then
    cp /opt/bootstrap/engine_version.txt /scaffold/engine_version.txt
fi

exec "$@"
