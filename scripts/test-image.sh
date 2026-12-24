#!/usr/bin/env bash
# Smoke test of the service image (docs/spec.md 16.3), as in pg-retrieve.
#
#   scripts/test-image.sh <image>
#
# Needs PGA_TEST_DSN (scripts/test-db.sh start). Runs the image as OpenShift would: an
# arbitrary UID in group 0, a read-only root filesystem, the example configuration
# mounted (Z: readable under SELinux). No core and no model: neither is needed to become ready.
set -euo pipefail

IMAGE=${1:?usage: $0 <image>}
ENGINE=${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}
PORT=${PGA_TEST_IMAGE_PORT:-18090}
NAME=pga-test-image-$$
SCHEMA=smoke_$$
: "${PGA_TEST_DSN:?PGA_TEST_DSN is not set; run scripts/test-db.sh start}"

cd "$(dirname "$0")/.."
CONFIG=$(mktemp -d)
cp -r config.example.yaml prompts "$CONFIG"
chmod -R a+rX "$CONFIG"

cleanup() {
    "$ENGINE" rm -f "$NAME" >/dev/null 2>&1 || true
    psql "$PGA_TEST_DSN" -qc "DROP SCHEMA IF EXISTS $SCHEMA CASCADE" >/dev/null 2>&1 || true
    rm -rf "$CONFIG"
}
trap cleanup EXIT

fail() {
    echo "FAIL: $*" >&2
    "$ENGINE" logs "$NAME" 2>&1 | tail -40 >&2 || true
    exit 1
}

# the libpq variables from the DSN (key=value pairs)
ENVS=()
for pair in $PGA_TEST_DSN; do
    key=${pair%%=*} value=${pair#*=}
    case $key in
    host) ENVS+=(-e "PGHOST=$value") ;;
    port) ENVS+=(-e "PGPORT=$value") ;;
    user) ENVS+=(-e "PGUSER=$value") ;;
    password) ENVS+=(-e "PGPASSWORD=$value") ;;
    dbname) ENVS+=(-e "PGDATABASE=$value") ;;
    sslmode) ENVS+=(-e "PGSSLMODE=$value") ;;
    esac
done
ENVS+=(
    -e PG_RETRIEVE_AGENT_CONFIG=/config/config.example.yaml
    -e PG_RETRIEVE_URL=http://127.0.0.1:9 -e MODEL_BASE_URL=http://127.0.0.1:9/v1
    -e CHAT_MODEL=none -e PGA_MODEL_API_KEY=none
    -e PGA_SERVER__PORT="$PORT" -e PGA_DATABASE__SCHEMA="$SCHEMA"
)

# rootless podman on a host that maps one UID (lxplus) can only run as the caller's
# own UID: map it onto the UID the container uses
OWN=() UID_ARGS=(--user 12345:0)
if [[ $(basename "$ENGINE") == podman ]] && [[ $(id -u) != 0 ]]; then
    OWN=(--userns=keep-id:uid=10001,gid=0)
    UID_ARGS=(--userns=keep-id:uid=12345,gid=0 --user 12345:0)
fi
RUN=(--network host --read-only "${UID_ARGS[@]}" -v "$CONFIG:/config:ro,Z" "${ENVS[@]}")

echo "1. the CLI runs, the default user is not root, SSL_CERT_FILE names a file"
"$ENGINE" run --rm "${OWN[@]}" "$IMAGE" --version || fail "--version"
"$ENGINE" run --rm "${OWN[@]}" --entrypoint sh "$IMAGE" -c \
    'test "$(id -u)" != 0 && test -s "$SSL_CERT_FILE"' || fail "user or SSL_CERT_FILE"

echo "2. the schema is migrated by the same image, under UID 12345 and read-only"
"$ENGINE" run --rm "${RUN[@]}" "$IMAGE" migrate || fail "migrate"

echo "3. the service gets ready and knows its agent"
"$ENGINE" run -d --name "$NAME" "${RUN[@]}" "$IMAGE" >/dev/null || fail "did not start"
url=http://127.0.0.1:$PORT
for _ in $(seq 1 120); do
    if curl -fsS "$url/ready" >/dev/null 2>&1; then break; fi
    sleep 0.5
done
curl -fsS "$url/health" >/dev/null || fail "/health"
curl -fsS "$url/ready" >/dev/null || fail "/ready"
code=$(curl -sS -o /dev/null -w '%{http_code}' "$url/v1/models")
[[ $code == 401 ]] || fail "/v1/models without a token: $code"

echo "4. it stops on SIGTERM"
"$ENGINE" stop -t 20 "$NAME" >/dev/null
code=$("$ENGINE" inspect -f '{{.State.ExitCode}}' "$NAME")
[[ $code == 0 || $code == 143 ]] || fail "exit code $code after SIGTERM"
echo "image $IMAGE passed"
