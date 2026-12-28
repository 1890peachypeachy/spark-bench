# NemoChonk Flash 422B on four DGX Sparks (production setup)

Served name `NemoChonk-Flash-422B`, lossless quant, endpoint `http://100.99.120.29:8888/v1`.
Engine: [MiaAI-Lab/NemoChonk-Engine](https://github.com/MiaAI-Lab/NemoChonk-Engine) at `8300e53`.
Head-to-head that led here: [`../ling33-tp4/h2h-nemochonk`](../ling33-tp4/h2h-nemochonk/README.md).

## Pieces

| Piece | Host | Unit | Job |
|---|---|---|---|
| `serve.py` | spark1 | `nemochonk.service` | Starts the engine, watches health and token progress, restarts it, falls back to Ling |
| tunnel | spark1 → spark3 | `nemochonk-tunnel.service` | Puts the engine's loopback port 8890 on spark3 as 127.0.0.1:18890 |
| `relay.py` | spark3 | `local-model-relay.service` | Holds the public URL, maps old model names, emulates JSON mode |

The engine listens on loopback only. The relay is the only thing on the public address.

## Operate

```bash
# spark1
systemctl --user status nemochonk nemochonk-tunnel
journalctl --user -u nemochonk -f
# spark3
journalctl --user -u local-model-relay -f
```

Incidents (freeze or crash) are logged under `spark1:~/nemochonk-prod/incidents/`.

## Roll back to Ling

```bash
# spark1
python3 ~/nemochonk-prod/serve.py rollback
```

This stops the engine and tunnel and starts the original four Ling containers. The relay
then serves Ling on the same URL, so no client needs to change. To make it stick across
reboots, also `systemctl --user disable nemochonk nemochonk-tunnel` on spark1.

## Differences from the Ling setup

- `response_format` JSON mode is not native. The relay turns it into an instruction, so
  output is very likely but not guaranteed to be valid JSON.
- Reasoning arrives in the `reasoning` field and is on by default.
- While a very long prompt is being read, other running requests slow down. The setting in
  `tune.env` (`NC_PREFILL_QUANTUM_MS=110`, `NC_ADMISSION_CREDIT_PCT=80`) trades their speed
  (about 45% of normal) for finishing the long prompt sooner: 137K tokens under four streams
  went from 338 s to 120 s.

## Client names

`rename.py` points Alma, GBrain and the LiteLLM bridge at the real name. Old names keep
working through the relay.
