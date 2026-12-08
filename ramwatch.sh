#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Erlend Bøe <erlendboe@users.noreply.github.com>
# ramwatch.sh CONTAINER [FLOOR_MB] [INTERVAL_S] [SAMPLES]
# Stop the engine before unified memory runs out.
#
# On a GB10 the driver fails allocations under ~1 GB of MemAvailable and the
# box can hard-lock / global-OOM instead of cleanly killing the container.
# Killing the container at a safe floor turns a dead session into a restart.
#
# The container may not exist yet when this starts, so wait for it to appear
# (up to WAIT_S seconds), then sample MemAvailable every INTERVAL_S seconds.
# SAMPLES consecutive samples below FLOOR_MB trigger the kill. Exits when the
# container is gone.
set -u
C="${1:?container name}"; FLOOR="${2:-4096}"; EVERY="${3:-1}"; NEED="${4:-2}"; WAIT_S="${5:-900}"
n=0
log(){ printf '%s ramwatch %s\n' "$(date -Is)" "$*"; }

log "waiting up to ${WAIT_S}s for container $C"
waited=0
while ! docker ps --format '{{.Names}}' | grep -qx "$C"; do
  if [ "$waited" -ge "$WAIT_S" ]; then log "$C never appeared; exiting"; exit 0; fi
  sleep 1; waited=$((waited + 1))
done

log "watching $C: MemAvailable floor ${FLOOR} MB, every ${EVERY}s, ${NEED} samples"
while :; do
  docker ps --format '{{.Names}}' | grep -qx "$C" || { log "$C is not running; exiting"; exit 0; }
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$avail" -lt "$FLOOR" ]; then n=$((n+1)); log "MemAvailable ${avail} MB < ${FLOOR} MB (${n}/${NEED})"; else n=0; fi
  if [ "$n" -ge "$NEED" ]; then
    log "stopping $C: MemAvailable ${avail} MB below ${FLOOR} MB for ${NEED} samples"
    docker kill "$C" >/dev/null 2>&1; docker logs --tail 8 "$C" 2>&1 | sed 's/^/   /'
    exit 3
  fi
  sleep "$EVERY"
done
