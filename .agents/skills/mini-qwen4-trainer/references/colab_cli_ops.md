# Google Colab CLI (`google-colab-cli`) Remote Training Operations

Field-tested runbook for operating Colab GPUs from macOS/Linux via `google-colab-cli`.

## 1. Local Setup (macOS arm64)

1. **Install with native arm64 Python** (avoids `cryptography` x86_64 Rust build failures if `uv` defaults to an x86_64 interpreter):
   ```bash
   uv tool install --python <arm64-python3.12-path> google-colab-cli
   colab version
   ```
2. **Generate an isolated Ed25519 key for Colab** — Colab's SSH endpoint **rejects `ssh-rsa` keys**. Name it `id_ed25519_colab` so OpenSSH does not override your default `~/.ssh/id_rsa` for GitHub or other servers:
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_colab -N "" -C "colab-cli"
   ```
3. **Authenticate once** (interactive browser OAuth):
   ```bash
   colab sessions
   colab usage
   ```

## 2. GPU Provisioning & Handling 503 Capacity Spikes

- Colab frequently returns HTTP `503 Service Unavailable` (after a 30s timeout) on `A100`, `H100`, or `G4` pools when capacity is tight, even with large compute-unit balances.
- Recommended fallback order: try `A100` (22s timeout) → `H100` (22s timeout) → **`L4`** (`2.73 CU/hr`, 22 GB VRAM, native BF16, usually allocates in ~4s) → `T4`.
- Always give sessions explicit names (`colab new -s mini-qwen4-l4 --gpu L4`).
- Never stop external `[?]` browser sessions unless the user explicitly asks.

## 3. SSH vs `colab exec` Best Practices

- **Single SSH slot**: Colab allows only one active `colab ssh` session per runtime (a second concurrent SSH returns HTTP `429`). Always pass `</dev/null` on non-interactive `colab ssh -i ~/.ssh/id_ed25519_colab -s <name> -- <cmd>` calls.
- **SSH idle drop (~2–3 min)**: Never run long training jobs attached to foreground SSH. Always detach with `nohup setsid ... > log 2>&1 </dev/null &` and `PYTHONUNBUFFERED=1`.
- **Use `colab exec -s <name>` for status & keepalive**: Runs over the Jupyter kernel channel without competing for the SSH slot. Use heredoc (`colab exec -s <name> <<'PY'`) rather than `echo '...'` so zsh never expands `\n`. If a transient `RuntimeError: Connection was lost.` occurs, retry once cleanly.

## 4. Preventing Colab Idle VM Reclaim (CRITICAL)

- **`tmux` / `nohup setsid` is NOT enough**: Colab reclaims VMs whose **Jupyter kernel** receives no external client activity for ~30 minutes, destroying the entire container including `tmux` and 99%-busy GPU processes.
- **Required Keepalive Pattern**:
  1. Schedule a **10–15 minute recurring `colab exec -s <name>` ping** (`*/10 * * * *`) that prints a timestamp, `nvidia-smi`, and `tail` of the training log.
  2. Remind the user to run `caffeinate -i` on macOS (or open `colab url -s <name> --open` in a browser tab) so laptop sleep does not pause the local keepalive schedule.
- **Google Drive Mount**: `colab drivemount -s <name>` requires an interactive TTY — ask the user to run that single command once after provisioning.

## 5. Teardown

Always stop the session when training and Drive mirroring complete to stop billing:
```bash
colab stop -s <name>
```
