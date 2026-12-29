#!/bin/sh
# Periodic Redis cleanup for the AWS buddy stack.
# Removes only stale finished speech jobs and empty leftover queues.
# Live meeting, calendar, reminder, and in-flight job keys are left alone.

set -eu

INTERVAL_SECONDS="${REDIS_CLEANUP_INTERVAL_SECONDS:-600}"
STALE_IDLE_SECONDS="${REDIS_SPEECH_STALE_IDLE_SECONDS:-7200}"
DEAD_LETTER_STREAM="${REDIS_DEAD_LETTER_STREAM:-buddy:dead-letter}"
DEAD_LETTER_RETENTION_MS=$((7 * 24 * 60 * 60 * 1000))

if [ -z "${REDIS_PASSWORD:-}" ]; then
  echo "redis-cleanup: REDIS_PASSWORD is required" >&2
  exit 1
fi

cli() {
  redis-cli -h redis -a "$REDIS_PASSWORD" --no-auth-warning "$@"
}

is_protected() {
  key="$1"
  case "$key" in
    buddy:*|speech_job:*|speech_vector_done:*|queue_api:*|phase2*) return 0 ;;
    speech_transcribe_queue|completed_speech_queue) return 0 ;;
    speech_transcribe_queue:migrating|speech_transcribe_queue:migration_failed) return 0 ;;
    completed_speech_queue:migrating|completed_speech_queue:migration_failed) return 0 ;;
  esac
  lowered=$(printf '%s' "$key" | tr 'A-Z' 'a-z')
  case "$lowered" in
    *meeting*|*calendar*|*reminder*) return 0 ;;
  esac
  return 1
}

job_id_from_payload() {
  payload="$1"
  case "$payload" in
    \{*)
      printf '%s' "$payload" | sed -n 's/.*"job_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p; s/.*"jobId"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1
      ;;
    *)
      printf '%s' "$payload"
      ;;
  esac
}

collect_active_ids() {
  active_file="$1"
  : > "$active_file"
  cli LRANGE speech_transcribe_queue 0 -1 | while IFS= read -r row; do
    job_id_from_payload "$row"
  done >> "$active_file"
  cli LRANGE completed_speech_queue 0 -1 >> "$active_file"
  cli XRANGE buddy:speech:jobs - + COUNT 500 | while IFS= read -r row; do
    job_id_from_payload "$row"
  done >> "$active_file"
  cli XRANGE buddy:vector:jobs - + COUNT 500 | while IFS= read -r row; do
    job_id_from_payload "$row"
  done >> "$active_file"
}

cleanup_once() {
  active_file=$(mktemp)
  collect_active_ids "$active_file"
  speech_expired=0
  speech_deleted=0
  ttl_restored=0
  empty_deleted=0

  cli --scan --pattern 'speech_job:*' | while IFS= read -r key; do
    [ -n "$key" ] || continue
    job_id=${key#speech_job:}
    if grep -Fxq "$job_id" "$active_file"; then
      continue
    fi
    status=$(cli HGET "$key" status | tr 'A-Z' 'a-z')
    case "$status" in
      completed|failed) ;;
      *) continue ;;
    esac
    ttl=$(cli TTL "$key")
    idle=$(cli OBJECT IDLETIME "$key" || echo 0)
    if [ "${idle:-0}" -ge "$STALE_IDLE_SECONDS" ]; then
      cli DEL "$key" >/dev/null
      echo deleted
    elif [ "${ttl:--1}" -lt 0 ]; then
      cli EXPIRE "$key" "$STALE_IDLE_SECONDS" >/dev/null
      echo expired
    fi
  done > "${active_file}.speech"

  speech_deleted=$(grep -c '^deleted$' "${active_file}.speech" || true)
  speech_expired=$(grep -c '^expired$' "${active_file}.speech" || true)

  cli --scan --pattern 'queue_api:event:*' | while IFS= read -r key; do
    [ -n "$key" ] || continue
    ttl=$(cli TTL "$key")
    if [ "${ttl:--1}" -lt 0 ]; then
      cli EXPIRE "$key" 86400 >/dev/null
      echo restored
    fi
  done > "${active_file}.ttl"
  cli --scan --pattern 'speech_vector_done:*' | while IFS= read -r key; do
    [ -n "$key" ] || continue
    ttl=$(cli TTL "$key")
    if [ "${ttl:--1}" -lt 0 ]; then
      cli EXPIRE "$key" 86400 >/dev/null
      echo restored
    fi
  done >> "${active_file}.ttl"
  ttl_restored=$(grep -c '^restored$' "${active_file}.ttl" || true)

  cli --scan | while IFS= read -r key; do
    [ -n "$key" ] || continue
    if is_protected "$key"; then
      continue
    fi
    kind=$(cli TYPE "$key")
    length=""
    if [ "$kind" = "list" ]; then
      length=$(cli LLEN "$key")
    elif [ "$kind" = "stream" ]; then
      length=$(cli XLEN "$key")
    else
      continue
    fi
    if [ "${length:-1}" -eq 0 ]; then
      cli DEL "$key" >/dev/null
      echo deleted
    fi
  done > "${active_file}.empty"
  empty_deleted=$(grep -c '^deleted$' "${active_file}.empty" || true)

  now_ms=$(cli TIME | head -n 1)
  now_ms=$((now_ms * 1000))
  cutoff_ms=$((now_ms - DEAD_LETTER_RETENTION_MS))
  before=$(cli XLEN "$DEAD_LETTER_STREAM" || echo 0)
  if [ "${before:-0}" -gt 0 ]; then
    cli XTRIM "$DEAD_LETTER_STREAM" MINID "${cutoff_ms}-0" >/dev/null || true
  fi
  after=$(cli XLEN "$DEAD_LETTER_STREAM" || echo 0)
  trimmed=$((before - after))
  if [ "$trimmed" -lt 0 ]; then
    trimmed=0
  fi

  echo "redis-cleanup: speech_expired=${speech_expired} speech_deleted=${speech_deleted} ttl_restored=${ttl_restored} empty_queues_deleted=${empty_deleted} dead_letter_trimmed=${trimmed}"
  rm -f "$active_file" "${active_file}.speech" "${active_file}.ttl" "${active_file}.empty"
}

cli PING >/dev/null
while true; do
  cleanup_once || echo "redis-cleanup: pass failed" >&2
  sleep "$INTERVAL_SECONDS"
done
