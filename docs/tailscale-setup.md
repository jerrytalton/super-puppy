# Tailscale Setup for Remote Access

Super Puppy uses Tailscale for remote access outside the LAN. LAN access works via mDNS without Tailscale. Tailscale adds encrypted access from anywhere plus HTTPS certs.

## First-time setup

### 1. Install Tailscale (standalone build)

**Do NOT use `brew install --cask tailscale`** — that installs the sandboxed App Store version which can't run Tailscale SSH.

Download the standalone `.pkg` from: https://tailscale.com/download/mac

### 2. Set the hostname

```bash
tailscale set --hostname super-puppy
```

### 3. Start Tailscale

```bash
tailscale up
```

Log in with your identity provider. Enable 2FA on that account.

### 4. Enable Tailscale SSH (optional)

```bash
sudo tailscale set --ssh
```

Allows SSH between tailnet machines without sshd. `install.sh` attempts this automatically.

### 5. Enable Remote Access

In the Super Puppy menu bar on the desktop: click **Remote Access** to toggle it on. This runs `tailscale serve` to proxy the two servers that check the access token over HTTPS:

| Port | Service |
|------|---------|
| 8100 | MCP server |
| 8101 | Profile server / Playground |

Ollama (11434) and MLX (8000) are not served: neither checks a token, so other devices reach models through the MCP and profile servers, which do.

No manual cert management needed — Tailscale handles TLS automatically.

## How it works

All services bind to `127.0.0.1` (localhost only). `tailscale serve` intercepts incoming Tailscale traffic and proxies it to localhost with TLS termination. Remote clients use `https://{fqdn}:{port}`.

When Remote Access is toggled off, Super Puppy removes its own proxies. Entries other apps added with `tailscale serve` stay.

## Accessing from iPhone/iPad

1. Install Tailscale on the iOS device and join the tailnet
2. On the server machine, turn on **Remote Access**, then choose **Tools → Copy Phone Link** in the Super Puppy menu (or click **📱 Share** in the Playground). The link carries the access token: send it only to yourself.
3. On the phone, open the link in Safari. The page saves the token, so reloads keep working (Safari may clear it after 7 days without a visit; the page then asks for the link again).
4. Tap Share → Add to Home Screen (PWA — works offline for cached pages). The home-screen app has its own storage, separate from Safari's, so the first time you open it, it asks for the link: paste the same one.

## Accessing from a laptop

The laptop's Super Puppy app automatically detects the desktop via Tailscale and switches to Client mode. The menu shows **Remote** (checked) when connected to the desktop.

The laptop needs the desktop's access token. The installer reads it from 1Password when you choose the client role; otherwise see [Remote is greyed out as "token rejected"](troubleshooting.md#remote-is-greyed-out-as-token-rejected).

In Remote, Claude's tools can't use files on the laptop yet; choose **Local** for those ([details](troubleshooting.md#this-tool-ran-on-another-mac-which-cant-open-your-files)).

To force local mode: click **Local** in the menu. The desktop stays available — click **Remote** to switch back anytime.

## Recommended ACLs

In the [Tailscale admin console](https://login.tailscale.com/admin/acls):

```json
{
  "acls": [
    {
      "action": "accept",
      "src": ["autogroup:owner"],
      "dst": ["super-puppy:*"],
      "comment": "Owner — full access to all Super Puppy ports"
    },
    {
      "action": "accept",
      "src": ["group:family"],
      "dst": ["super-puppy:8101"],
      "comment": "Playground — family"
    }
  ],
  "groups": {
    "group:family": ["user1@example.com", "user2@example.com"]
  }
}
```

## Troubleshooting

**"Connection failed" in Playground or Profiles:**
- Is Remote Access enabled on the desktop? (Check for checkmark in menu)
- Run `tailscale serve status` on the desktop to verify proxies are active
- Verify the device is on the same tailnet: `tailscale status`

**Copy Diagnostics** (desktop menu bar) dumps mode, versions, service status, and recent logs to clipboard — useful for remote debugging.
