#!/bin/bash
#
# Test remote access to the desktop's profile server and MCP server
# via Tailscale, simulating what an iOS device or remote laptop sees.
#
# Usage: bash tests/test_remote_access.sh
#
# Requires: tailscale running, desktop reachable, Remote Access enabled, and
# this Mac's token in ~/.config/local-models/mcp_auth_token (the desktop's).
# Runs from any Mac on the tailnet, the desktop included.

set -euo pipefail

CONF="$HOME/.config/local-models/network.conf"
TOKEN_FILE="$HOME/.config/local-models/mcp_auth_token"

TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE" 2>/dev/null || true)
if [ -z "$TOKEN" ]; then
    echo "FAIL: no token in $TOKEN_FILE"
    exit 1
fi

# Resolve desktop Tailscale FQDN and IP
TS_JSON=$(tailscale status --json 2>/dev/null)
TS_HOSTNAME=$(grep 'TAILSCALE_HOSTNAME' "$CONF" | cut -d'"' -f2)

read -r DESKTOP_IP DESKTOP_FQDN < <(echo "$TS_JSON" | TS_HOSTNAME="$TS_HOSTNAME" python3 -c "
import json, os, sys
d = json.load(sys.stdin)
for node in [d.get('Self') or {}, *d.get('Peer', {}).values()]:
    if node.get('HostName') == os.environ['TS_HOSTNAME']:
        ip = next((ip for ip in node.get('TailscaleIPs', []) if '.' in ip), '')
        print(ip, node.get('DNSName', '').rstrip('.'))
        break
" 2>/dev/null || true)

if [ -z "${DESKTOP_IP:-}" ] || [ -z "${DESKTOP_FQDN:-}" ]; then
    echo "FAIL: Desktop '$TS_HOSTNAME' not found on the tailnet"
    exit 1
fi

echo "Desktop: $TS_HOSTNAME ($DESKTOP_IP)"
echo "FQDN:    $DESKTOP_FQDN"
echo ""

PASS=0
FAIL=0

# status_of URL [token]: the HTTP status, or 000 when nothing answers. The
# token goes in through a file descriptor, so it never shows up in ps.
status_of() {
    local url="$1" auth="${2:-}" code
    if [ "$auth" = "token" ]; then
        code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 5 \
            -H @<(printf 'Authorization: Bearer %s\n' "$TOKEN") "$url" 2>/dev/null) || true
    else
        code=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout 5 \
            "$url" 2>/dev/null) || true
    fi
    echo "${code:-000}"
}

# check NAME URL EXPECTED [token]
check() {
    local name="$1" url="$2" expect="$3" auth="${4:-}" code
    code=$(status_of "$url" "$auth")
    if [ "$code" = "$expect" ]; then
        echo "  PASS  $name ($code)"
        PASS=$((PASS + 1))
    elif [ "$code" = "000" ]; then
        echo "  FAIL  $name (connection failed, expected $expect)"
        FAIL=$((FAIL + 1))
    else
        echo "  FAIL  $name (expected $expect, got $code)"
        FAIL=$((FAIL + 1))
    fi
}

check_not_served() {
    local name="$1" url="$2" code
    code=$(status_of "$url")
    if [ "$code" = "000" ]; then
        echo "  PASS  $name (not served)"
        PASS=$((PASS + 1))
    else
        echo "  FAIL  $name (served: answered $code)"
        FAIL=$((FAIL + 1))
    fi
}

MCP="https://$DESKTOP_FQDN:8100"
echo "== MCP Server (port 8100) =="
check "/api/mcp-models, no token" "$MCP/api/mcp-models" 200
check "/mcp, no token"            "$MCP/mcp"            403
check "/gpu, no token"            "$MCP/gpu"            403
check "/activity, no token"       "$MCP/activity"       403
check "/gpu, token"               "$MCP/gpu"            200 token
check "/activity, token"          "$MCP/activity"       200 token
echo ""

PROFILE_PORT=$(grep '^PROFILE_PORT' "$CONF" | sed 's/.*=//; s/"//g; s/^ *//' || true)
PROFILE="https://$DESKTOP_FQDN:${PROFILE_PORT:-8101}"
echo "== Profile Server / Playground (port ${PROFILE_PORT:-8101}) =="
# A home-screen web app opens these before it has the token.
check "/tools, no token"         "$PROFILE/tools"         200
check "/manifest.json, no token" "$PROFILE/manifest.json" 200
check "/sw.js, no token"         "$PROFILE/sw.js"         200
check "/api/system, no token"    "$PROFILE/api/system"    403
check "/audit, no token"         "$PROFILE/audit"         403
# What the Playground fetches on load.
check "/api/models"   "$PROFILE/api/models"   200 token
check "/api/tasks"    "$PROFILE/api/tasks"    200 token
check "/api/profiles" "$PROFILE/api/profiles" 200 token
check "/api/system"   "$PROFILE/api/system"   200 token
check "/api/gpu"      "$PROFILE/api/gpu"      200 token
echo ""

echo "== Backends, never served (they check no token) =="
check_not_served "Ollama (11434)" "https://$DESKTOP_FQDN:11434/api/tags"
check_not_served "MLX (8000)"     "https://$DESKTOP_FQDN:8000/v1/models"
check_not_served "ds4 (8002)"     "https://$DESKTOP_FQDN:8002/v1/models"
check_not_served "laya (8003)"    "https://$DESKTOP_FQDN:8003/v1/models"
echo ""

echo "== Results: $PASS passed, $FAIL failed (of $((PASS + FAIL))) =="

if [ "$FAIL" -gt 0 ]; then
    echo ""
    echo "Troubleshooting:"
    echo "  - Is Remote Access enabled on the desktop menu bar?"
    echo "  - Run 'tailscale serve status' on the desktop to check proxies"
    echo "  - A backend still served: turn Remote Access off and on again"
    echo "  - Check /tmp/local-models-profile-server.log on the desktop"
    exit 1
fi
