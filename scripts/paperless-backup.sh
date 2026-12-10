#!/usr/bin/env bash
# paperless-backup.sh — Export Paperless-ngx data and rsync to rsync.net
# Intended to run as a daily cron job on athena.
#
# What gets backed up:
#   1. document_exporter output (metadata, tags, DB) → /mnt/paperless/export
#   2. media directory (original + archived documents) → /mnt/paperless/media
#
# Prerequisites:
#   - SSH key auth configured for rsync.net (de3360@de3360.rsync.net)
#   - Paperless container named "paperless-webserver-1" (adjust CONTAINER below)
#   - ntfy topic URL set in NTFY_URL below

set -euo pipefail

# --- Configuration -----------------------------------------------------------
CONTAINER="paperless-webserver-1"      # docker container name
EXPORT_DIR="/mnt/paperless/export"
MEDIA_DIR="/mnt/paperless/media"
RSYNC_DEST="de3360@de3360.rsync.net:paperless"
SSH_KEY="/home/jayco/.ssh/id_ed25519"   # explicit key for sudo context
RSYNC_SSH="ssh -i $SSH_KEY"
NTFY_URL="https://ntfy.sh/DeXteR114thisISmy25SECRETpassCoDe"                            # e.g. https://ntfy.sh/your-topic
LOG_FILE="/var/log/paperless-backup.log"

# --- Helpers ------------------------------------------------------------------
timestamp() { date '+%Y-%m-%d %H:%M:%S'; }

log() { echo "[$(timestamp)] $*" | tee -a "$LOG_FILE"; }

notify() {
    local title="$1" message="$2" priority="${3:-3}" tags="${4:-floppy_disk}"
    if [[ -n "$NTFY_URL" ]]; then
        curl -sf \
            -H "Title: $title" \
            -H "Priority: $priority" \
            -H "Tags: $tags" \
            -d "$message" \
            "$NTFY_URL" >/dev/null 2>&1 || true
    fi
}

# --- Main ---------------------------------------------------------------------
log "=== Paperless backup started ==="

ERRORS=()

# Step 1: Run document_exporter inside the Paperless container
log "Running document_exporter..."
if docker exec "$CONTAINER" document_exporter ../export >> "$LOG_FILE" 2>&1; then
    log "Export complete."
else
    log "ERROR: document_exporter failed."
    ERRORS+=("document_exporter failed")
fi

# Step 2: Rsync export directory
log "Rsyncing export directory..."
if rsync -avz --delete -e "$RSYNC_SSH" "$EXPORT_DIR/" "$RSYNC_DEST/export/" >> "$LOG_FILE" 2>&1; then
    log "Export rsync complete."
else
    log "ERROR: Export rsync failed."
    ERRORS+=("export rsync failed")
fi

# Step 3: Rsync media directory
log "Rsyncing media directory..."
if rsync -avz --delete -e "$RSYNC_SSH" "$MEDIA_DIR/" "$RSYNC_DEST/media/" >> "$LOG_FILE" 2>&1; then
    log "Media rsync complete."
else
    log "ERROR: Media rsync failed."
    ERRORS+=("media rsync failed")
fi

# --- Report -------------------------------------------------------------------
if [[ ${#ERRORS[@]} -eq 0 ]]; then
    EXPORT_SIZE=$(du -sh "$EXPORT_DIR" 2>/dev/null | cut -f1 || echo "unknown")
    MEDIA_SIZE=$(du -sh "$MEDIA_DIR" 2>/dev/null | cut -f1 || echo "unknown")
    log "Backup completed successfully. Export: $EXPORT_SIZE, Media: $MEDIA_SIZE"
    notify "Paperless backup OK" "Export: $EXPORT_SIZE, Media: $MEDIA_SIZE" "3" "white_check_mark,floppy_disk"
else
    FAIL_MSG=$(printf '%s; ' "${ERRORS[@]}")
    log "Backup completed with errors: $FAIL_MSG"
    notify "Paperless backup FAILED" "$FAIL_MSG" "4" "rotating_light,floppy_disk"
fi

log "=== Paperless backup finished ==="
