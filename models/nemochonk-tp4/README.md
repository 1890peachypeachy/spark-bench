# NemoChonk Flash 422B on four DGX Sparks (production setup — spark3 unified head)

Served name `NemoChonk-Flash-422B-FITQ2-3.5bpw` (alias `spark-local`), endpoint `http://100.99.120.29:8888/v1`.
Engine: [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) at `8300e53` (`--slots 8`, `NFS_DOCKER=1`).
Head-to-head that led here: [`../ling33-tp4/h2h-nemochonk`](../ling33-tp4/h2h-nemochonk/README.md).

## Pieces (All Head Services on `spark3`)

| Piece | Host | Unit | Job |
|---|---|---|---|
| `serve.py` | `spark3` | `nemochonk.service` | Starts TP=4 engine (rank 0 on `spark3`, ranks 1–3 on `spark1/2/4`, loopback `:8890`, `--slots 8`), watches health/progress |
| `relay.py` | `spark3` | `local-model-relay.service` | Public `:8888` front door → `127.0.0.1:8890` (`RELAY_SLOTS=8`), echoes `spark-local`, translates `/v1/responses`, emulates JSON mode |

The engine listens on loopback (`127.0.0.1:8890`) only. No SSH tunnel is required — both the engine head and relay live on `spark3`.

## Operate

```bash
# spark3 (unified head)
systemctl --user status nemochonk local-model-relay
journalctl --user -u nemochonk -f
journalctl --user -u local-model-relay -f
```

Incidents (freeze or crash) are logged under `spark3:~/nemochonk-prod/incidents/`.

## Roll back to Ling

```bash
# spark3
python3 ~/nemochonk-prod/serve.py rollback
```

This stops the engine and starts the original four Ling containers (`:8899`). The relay
then forwards to Ling on the same URL, so no client needs to change. To make it stick across
reboots, also `systemctl --user disable nemochonk` on `spark3`.

## Notes

- `spark3` runs host kernel `nfs-server` on `:2049`, so `local.sh` and `tune.env` set `NFS_DOCKER=1` to run the userspace NFS-Ganesha sidecar on `:2053` over `10.73.0.3`.
- Both the engine (`MAX_SLOTS=8`) and relay (`RELAY_SLOTS=8`) cap concurrency at 8.
- `response_format` JSON mode is emulated by `relay.py` (system instruction + fence stripping).
