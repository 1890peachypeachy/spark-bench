#!/usr/bin/env python3
"""Surgical 2-point patch for vLLM dev872 Scheduler prefill-decode interleaving.

1. Keeps `--prefill-schedule-interval` active even when requests are waiting on
   token budget (`prefill_capacity_bound`), pausing only on KV exhaustion
   (`prefill_kv_stopped`). Solo cold prefills remain untouched because
   `defer_prefills` is already gated by `any(not r.is_prefill_chunk for r in self.running)`.
2. Emits a one-time `LING_INTERLEAVE_STRICT` startup log line for ground-truth
   verification in container boot logs.
"""
import sys
from pathlib import Path

OLD_THROTTLE = "            else throttle_prefills and not self.prefill_capacity_bound"
NEW_THROTTLE = (
    "            else throttle_prefills and not self.prefill_kv_stopped"
    "  # LING_INTERLEAVE_STRICT"
)

OLD_INIT = "        self.prefill_kv_stopped = False"
NEW_INIT = (
    "        self.prefill_kv_stopped = False\n"
    "        if self.scheduler_config.prefill_schedule_interval > 1:\n"
    "            logger.info(\n"
    '                "LING_INTERLEAVE_STRICT active: interval=%d long_prefill_threshold=%d",\n'
    "                self.scheduler_config.prefill_schedule_interval,\n"
    "                self.scheduler_config.long_prefill_token_threshold,\n"
    "            )"
)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <src_scheduler.py> <dst_scheduler.py>")
    src = Path(sys.argv[1]).read_text()
    if src.count(OLD_THROTTLE) != 1:
        raise SystemExit(f"Expected 1 throttle anchor, found {src.count(OLD_THROTTLE)}")
    if src.count(OLD_INIT) != 1:
        raise SystemExit(f"Expected 1 init anchor, found {src.count(OLD_INIT)}")
    out = src.replace(OLD_THROTTLE, NEW_THROTTLE, 1).replace(OLD_INIT, NEW_INIT, 1)
    compile(out, sys.argv[2], "exec")
    Path(sys.argv[2]).write_text(out)
    print(f"PATCHED_OK -> {sys.argv[2]} ({len(out)} bytes)")


if __name__ == "__main__":
    main()
