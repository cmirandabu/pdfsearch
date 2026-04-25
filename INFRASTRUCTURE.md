# Research Galaxy Infrastructure

## VM

| Property | Value |
|---|---|
| Name | vm-test2 |
| Resource Group | rg-research-galaxy |
| Region | East US 2 |
| Size | Standard_B2s |
| OS | Ubuntu 22.04 |
| Public IP | 20.242.93.235 |
| App Port | 8000 |

**App URL:** http://20.242.93.235:8000/static/galaxy.html

## Services on VM

- **Qdrant** — runs as Docker container (`qdrant/qdrant:latest`), port 6333, volume `qdrant_data`
- **galaxy.service** — systemd service running `python3 main.py`, auto-restarts on failure and on reboot
- **EnvironmentFile** — `/home/azureuser/app/.env` loaded by systemd for Azure OpenAI credentials

## Auto Start/Stop

Managed by Azure Automation Account `galaxy-automation` in `rg-research-galaxy`.

| Runbook | Schedule |
|---|---|
| Start-GalaxyVM | Mon–Fri 7:00 AM ET |
| Stop-GalaxyVM | Mon–Fri 8:00 PM ET |

Weekends: VM stays off.

## Azure OpenAI

- Endpoint: projectnest-resource-4425.cognitiveservices.azure.com
- Deployment: gpt-4.1-mini-600321
- API Version: 2025-01-01-preview

## Qdrant

- Collection: `pdf_search`
- Vectors: 28,773
- Embedding model: BAAI/bge-base-en-v1.5 (768 dimensions)
- Data restored from local snapshot: `snapshot/pdf_search-7307149486144563-2026-04-23-00-43-02.snapshot`

## SSH Access

```bash
ssh azureuser@20.242.93.235
```

Key generated via `az vm create --generate-ssh-keys` stored in `~/.ssh/`.

## April 2026 Migration Notes

- Original VM (`vm-qdrant`, East US) became unreachable due to East US regional infrastructure issues
- VM agent was unresponsive; SSH, Run Command, Serial Console all failed
- New VM created in East US 2 where provisioning works correctly
- Qdrant data restored from local snapshot (no data loss)
- Automation runbooks updated from `vm-qdrant` to `vm-test2`
- Azure OpenAI credentials now loaded via systemd EnvironmentFile (not auto-loaded from .env)
