# Security and private deployment

## Supported trust model

PrimerBench is a single-operator research and benchmarking tool. Its dashboard is read-only at the HTTP interface, listens on 127.0.0.1, and has no application-level authentication. Local processes with access to that port can read experiment metadata. Never bind the service to a public or shared network interface or publish it through an unauthenticated reverse proxy.

- The dashboard validates Host and Origin, does not enable CORS, uses DOM textContent for experiment values, and restricts browser script/style execution to the exact embedded assets with SHA-256 CSP hashes.
- Browser framing is denied. There are no HTTP endpoints for starting inference, changing configuration, importing reports, or executing tools.
- Only import trusted, locally generated reports. The archive omits ordinary generated failure text, prompts, and endpoint URLs, but endpoint names and metadata are not automatically anonymous. Review metadata before sharing.
- Keep local config, raw results, database files, and credentials out of version control. Use environment variables for API keys. HTTP inference endpoints are appropriate only on a trusted protected network; use HTTPS or an authenticated encrypted tunnel for untrusted networks.
- The client rejects HTTP redirects. The SQL and Python graders operate on constrained fixtures and expressions; neither is a general-purpose security sandbox. Tool-call evaluations do not execute tool calls.

## Deploy to a private Linux VM

Recommended starting point: one dedicated unprivileged service account, 2 vCPUs, 2–4 GiB RAM, and local persistent storage for experiment history. GPU resources stay on existing inference hosts. The VM is a dashboard/archive host, not a new inference server. Use an existing private network and SSH access.

Install a reviewed release under a dedicated non-root account, create a virtual environment, and install the package. Keep the application code separate from the persistent data directory.

For a local deployment smoke test, from the installed repository:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
mkdir -p "$HOME/.local/share/primerbench"
chmod 700 "$HOME/.local/share/primerbench"
python -m primerbench.web --db "$HOME/.local/share/primerbench/history.sqlite3" --port 8765
```

Use a service manager such as systemd for long-running operation after validating the installation. Keep the process unprivileged and the database on local storage. Do not copy an actively changing SQLite file directly; use SQLite's backup API or stop writers before copying.

From the workstation, after stopping any local service using port 8765:

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@PRIVATE_VM_HOST
```

Open http://127.0.0.1:8765. The SSH tunnel supplies the authenticated private transport; the application itself remains loopback-only. Replace USER and PRIVATE_VM_HOST with the actual account and private address. Do not weaken Host/Origin checks to make a reverse proxy work.

## Release security checklist

- Run lint, scoped type checking, unit and integration tests, and Docker smoke checks.
- Review staged/tracked files and commit history for secrets and private configuration before publishing.
- Confirm the dashboard cannot be reached directly from another machine, and verify approved SSH tunnel access.
- Verify the dashboard loads and renders reports under the restrictive CSP.
- Back up the experiment database and validate restoration.

## Remaining limitations

This is a focused source-level hardening review, not a penetration test or a production security certification. The built-in HTTP server is not intended for multi-tenant or Internet-facing deployments. The dashboard does not implement identity, per-user access control, rate limiting, or an audit trail. Configurations and imported reports must be trusted. Inference credentials, model server security, host patching, backup policy, and SSH authorization remain operator responsibilities. No remote host has been provisioned by these instructions.
