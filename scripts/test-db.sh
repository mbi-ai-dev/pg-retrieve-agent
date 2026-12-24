#!/usr/bin/env bash
# Start or stop a disposable PostgreSQL 17 for the tests (as in pg-retrieve).
#
#   scripts/test-db.sh start   # prints the PGA_TEST_DSN to export
#   scripts/test-db.sh stop
#
# The data lives in a tmpfs and is gone after stop. Works with rootless podman on
# hosts that map a single UID and have no rootless port forwarding (as on lxplus):
# the server runs under the caller's UID and listens on the host network.
set -euo pipefail

NAME=${PGA_TEST_CONTAINER:-pga-test}
PORT=${PGA_TEST_PORT:-55433}
IMAGE=${PGA_TEST_IMAGE:-docker.io/pgvector/pgvector:0.8.2-pg17}
ENGINE=${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}
DSN="host=127.0.0.1 port=$PORT user=postgres password=test dbname=postgres sslmode=disable"

case "${1:-}" in
start)
    "$ENGINE" rm -f "$NAME" >/dev/null 2>&1 || true
    "$ENGINE" run -d --name "$NAME" --network host \
        --userns=keep-id --user "$(id -u):$(id -g)" \
        --tmpfs /var/lib/postgresql/data:rw,mode=1777,size=1g \
        --tmpfs /var/run/postgresql:rw,mode=1777 \
        -e POSTGRES_PASSWORD=test \
        "$IMAGE" -c port="$PORT" -c listen_addresses=127.0.0.1 >/dev/null
    for _ in $(seq 1 60); do
        if psql "$DSN" -Atc 'select 1' >/dev/null 2>&1; then
            echo "export PGA_TEST_DSN='$DSN'"
            exit 0
        fi
        sleep 1
    done
    echo "database did not come up; see: $ENGINE logs $NAME" >&2
    exit 1
    ;;
stop)
    "$ENGINE" rm -f "$NAME" >/dev/null
    ;;
*)
    echo "usage: $0 start|stop" >&2
    exit 2
    ;;
esac
