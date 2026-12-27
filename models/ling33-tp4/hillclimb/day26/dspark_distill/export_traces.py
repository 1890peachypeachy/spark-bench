#!/usr/bin/env python3
"""Non-disruptive, secret-scrubbing Hermes + Alma trace exporter for DSpark distillation.

Reads local SQLite stores strictly read-only (no writes, no network, no GPU touches)
and emits OpenAI-style multi-turn conversation JSONL suitable for:
  - on-policy regeneration by Ling-3.3-flash (recommended to avoid off-policy drift)
  - offline target hidden-state capture (layers [56, 64, 72] for Ling-3.3-flash-dspark)
  - ASpec / SpecForge / NeMo AutoModel / custom PyTorch LoRA distillation

NOTE: Most local turns originate from GLM-5.3-Flash-EXL3 / Claude / GPT / Gemini rather
than Ling-3.3-flash. Treat exported traces as prompts + multi-turn agent/tool contexts
and regenerate assistant completions with Ling-3.3-flash before serious distillation.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_HERMES_ROOT = "/Users/agent/.hermes"
DEFAULT_ALMA_DB = "/Users/agent/Library/Application Support/alma/chat_threads.db"
DEFAULT_EXCLUDED_PROFILES = ("freud", "therapyconsult", "voice-mia", "sila", "astrid")

# High-confidence secret / credential redaction rules (applied in order).
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}")),
    ("stripe_key", re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("google_oauth", re.compile(r"\bya29\.[0-9A-Za-z_.-]{20,}")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}")),
    ("gitlab_pat", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("shopify_token", re.compile(r"\bshp(?:at|ca|pa|ss)_[A-Fa-f0-9]{24,}")),
    ("meta_token", re.compile(r"\bEAA[A-Za-z0-9]{30,}")),
    ("tailscale_key", re.compile(r"\btskey-(?:auth|api|client)-[A-Za-z0-9-]{12,}")),
    ("sendgrid_key", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}")),
    ("mailgun_key", re.compile(r"\bkey-[A-Fa-f0-9]{32}\b")),
    ("webhook_secret", re.compile(r"\bwhsec_[A-Za-z0-9]{16,}")),
    ("linear_key", re.compile(r"\blin_api_[A-Za-z0-9]{20,}")),
    ("notion_key", re.compile(r"\b(?:ntn|secret)_[A-Za-z0-9]{24,}")),
    ("tavily_key", re.compile(r"\btvly-[A-Za-z0-9_-]{16,}")),
    ("firecrawl_key", re.compile(r"\bfc-[A-Fa-f0-9]{28,}\b")),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    (
        "url_creds",
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@\"']{1,80}):([^/\s@\"']{1,120})@"),
    ),
    (
        "auth_header",
        re.compile(
            r"(?i)(\b(?:authorization|proxy-authorization|x-api-key|x-auth-token|x-access-token|cookie|set-cookie)\s*[:=]\s*['\"]?)(?:Bearer\s+|Basic\s+)?[^\s'\",;\r\n]{8,}"
        ),
    ),
    (
        "bearer_inline",
        re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{16,}"),
    ),
    (
        "secret_assignment",
        re.compile(
            r"""(?ix)
            (\b(?:[A-Z0-9_]*(?:API_KEY|APIKEY|ACCESS_KEY|SECRET_KEY|CLIENT_SECRET|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|BEARER_TOKEN|BOT_TOKEN|PRIVATE_KEY|WEBHOOK_SECRET|BW_SESSION|PASSWORD|PASSWD|SESSION_TOKEN|MASTER_KEY|DATABASE_URL|POSTGRES_URL|REDIS_URL|MONGO_URI|CF_TOKEN|OPENAI_KEY|ANTHROPIC_KEY|DISCORD_TOKEN|TELEGRAM_TOKEN|STRIPE_KEY|META_TOKEN|SHOPIFY_TOKEN|GBRAIN_TOKEN))\s*[:=]\s*)
            (?:(['"])[^'"\r\n]{4,}\2|[^\s'",;}\]]{6,})
            """
        ),
    ),
    (
        "flag_secret",
        re.compile(
            r"(?i)(--?(?:api[-_]?key|token|password|passwd|secret|client[-_]?secret|access[-_]?token|bearer)(?:=|\s+))(['\"]?)[^\s'\",;]{8,}\2"
        ),
    ),
    (
        "slack_webhook",
        re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/_-]+"),
    ),
    (
        "discord_webhook",
        re.compile(r"https://(?:ptb\.|canary\.)?discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+"),
    ),
    (
        "home_ip_secret_token",
        re.compile(r"\b[A-Fa-f0-9]{64}\b"),  # leave alone? Wait: SHA256 hashes are useful in bench logs; handled separately below.
    ),
]
# Remove standalone 64-hex rule so we don't corrupt legitimate SHA256 hashes in Spark logs.
SECRET_PATTERNS = [pair for pair in SECRET_PATTERNS if pair[0] != "home_ip_secret_token"]

# Residual audit patterns: if ANY match remains in exported output, fail verification.
AUDIT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("openai_key", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}")),
    ("stripe_key", re.compile(r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("shopify_token", re.compile(r"\bshp(?:at|ca|pa|ss)_[A-Fa-f0-9]{24,}")),
    ("meta_token", re.compile(r"\bEAA[A-Za-z0-9]{30,}")),
    ("tailscale_key", re.compile(r"\btskey-(?:auth|api|client)-[A-Za-z0-9-]{12,}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("bearer_inline", re.compile(r"(?i)\bBearer\s+(?!<REDACTED)[A-Za-z0-9._~+/=-]{16,}")),
    ("url_creds", re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://(?!<REDACTED)[^/\s:@\"']+:[^/\s@\"']+@")),
]

# Light PII scrubbing (preserves SSH/git host syntax like git@github.com, spark3@10.73.0.3).
EMAIL_RE = re.compile(
    r"\b(?!(?:git|ssh|root|agent|spark\d?|ubuntu|admin|noreply|no-reply|user|info|support|example)@)"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,15}\b"
)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)[-.\s]\d{3}[-.\s]\d{4}\b")


# Fast pre-filter keyword guards to avoid running heavy regexes on text without hits.
_SECRET_HINT_RE = re.compile(
    r"PRIVATE KEY|sk-|pk_live|pk_test|rk_live|rk_test|AIza|ya29\.|gh[pousr]_|github_pat_|"
    r"glpat-|xox[baprs]-|AKIA|ASIA|hf_|shp(?:at|ca|pa|ss)_|EAA|tskey-|SG\.|key-|whsec_|"
    r"lin_api_|ntn_|secret_|tvly-|fc-|eyJ|://|bearer|basic|authorization|cookie|x-api-key|"
    r"x-auth-token|x-access-token|api[-_]?key|apikey|access[-_]?key|secret|token|password|"
    r"passwd|bw_session|database_url|postgres_url|redis_url|mongo_uri|slack\.com/services|"
    r"discord(?:app)?\.com/api/webhooks",
    re.IGNORECASE,
)

# Each entry: (name, substring_hint_lower_or_None, compiled_regex)
_FAST_SECRET_PATTERNS: list[tuple[str, tuple[str, ...] | None, re.Pattern[str]]] = [
    (name, None, pat) for name, pat in SECRET_PATTERNS
]
_HINT_MAP: dict[str, tuple[str, ...]] = {
    "private_key": ("private key",),
    "anthropic_key": ("sk-ant-",),
    "openai_key": ("sk-",),
    "stripe_key": ("_live_", "_test_"),
    "google_api_key": ("aiza",),
    "google_oauth": ("ya29.",),
    "github_token": ("ghp_", "gho_", "ghu_", "ghs_", "ghr_"),
    "github_pat": ("github_pat_",),
    "gitlab_pat": ("glpat-",),
    "slack_token": ("xox",),
    "aws_access_key": ("akia", "asia"),
    "hf_token": ("hf_",),
    "shopify_token": ("shpat_", "shpca_", "shppa_", "shpss_"),
    "meta_token": ("eaa",),
    "tailscale_key": ("tskey-",),
    "sendgrid_key": ("sg.",),
    "mailgun_key": ("key-",),
    "webhook_secret": ("whsec_",),
    "linear_key": ("lin_api_",),
    "notion_key": ("ntn_", "secret_"),
    "tavily_key": ("tvly-",),
    "firecrawl_key": ("fc-",),
    "jwt": ("eyj",),
    "url_creds": ("://",),
    "auth_header": ("authorization", "x-api-key", "x-auth-token", "x-access-token", "cookie"),
    "bearer_inline": ("bearer",),
    "secret_assignment": ("key", "token", "secret", "pass", "session", "url", "uri"),
    "flag_secret": ("--", "-api", "-token", "-pass", "-secret", "-bearer"),
    "slack_webhook": ("hooks.slack.com",),
    "discord_webhook": ("api/webhooks/",),
}
_FAST_SECRET_PATTERNS = [
    (name, _HINT_MAP.get(name), pat) for name, pat in SECRET_PATTERNS
]
# Replace private_key regex with a non-backtracking bounded match (max 16KB body).
_FAST_SECRET_PATTERNS = [
    (
        name,
        hints,
        re.compile(r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----[\s\S]{0,16000}?-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----")
        if name == "private_key"
        else pat,
    )
    for name, hints, pat in _FAST_SECRET_PATTERNS
]


def scrub_text(text: str, counts: Counter[str], scrub_pii: bool = True) -> str:
    if not text:
        return text
    s = text
    # Avoid scanning huge lines with 30 regexes when no hint token is present.
    s_low = s.lower()
    if _SECRET_HINT_RE.search(s):
        for name, hints, pat in _FAST_SECRET_PATTERNS:
            if hints and not any(h in s_low for h in hints):
                continue
            if name == "url_creds":
                def _repl_url(m: re.Match[str]) -> str:
                    counts[name] += 1
                    return f"{m.group(1)}<REDACTED_USER>:<REDACTED_PASS>@"
                s = pat.sub(_repl_url, s)
            elif name in ("auth_header", "bearer_inline", "secret_assignment", "flag_secret"):
                def _repl_prefix(m: re.Match[str]) -> str:
                    counts[name] += 1
                    return f"{m.group(1)}<REDACTED_{name.upper()}>"
                s = pat.sub(_repl_prefix, s)
            else:
                def _repl_plain(_m: re.Match[str], _name: str = name) -> str:
                    counts[_name] += 1
                    return f"<REDACTED_{_name.upper()}>"
                s = pat.sub(_repl_plain, s)
    if scrub_pii:
        if "@" in s:
            def _repl_email(_m: re.Match[str]) -> str:
                counts["email"] += 1
                return "<REDACTED_EMAIL>"
            s = EMAIL_RE.sub(_repl_email, s)
        if "-" in s or "(" in s or "." in s or " " in s:
            def _repl_phone(_m: re.Match[str]) -> str:
                counts["phone"] += 1
                return "<REDACTED_PHONE>"
            s = PHONE_RE.sub(_repl_phone, s)
    return s


def truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + "\n...[TRUNCATED]"


def open_ro_sqlite(db_path: str) -> sqlite3.Connection:
    # Read-only URI; does not modify DB files.
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.execute("PRAGMA query_only = ON")
    return conn


def sanitize_tool_name(raw: str) -> str:
    name = (raw or "tool").strip()
    if "\n" in name or len(name) > 64 or " " in name and len(name) > 24:
        return "shell_tool"
    return re.sub(r"[^A-Za-z0-9_.:-]", "_", name)[:64] or "tool"


def iter_hermes_dbs(hermes_root: str, excluded: set[str], include_private: bool) -> list[tuple[str, str]]:
    dbs: list[tuple[str, str]] = []
    root_db = os.path.join(hermes_root, "state.db")
    if os.path.isfile(root_db):
        dbs.append(("root", root_db))
    for p in sorted(glob.glob(os.path.join(hermes_root, "profiles", "*", "state.db"))):
        prof = os.path.basename(os.path.dirname(p))
        if not include_private and prof in excluded:
            continue
        dbs.append((prof, p))
    return dbs


def load_hermes_sessions(
    profile: str,
    db_path: str,
    *,
    include_compacted: bool,
    include_system: bool,
    include_tool_outputs: bool,
    max_msg_chars: int,
    max_session_chars: int,
    min_asst_turns: int,
    model_re: re.Pattern[str] | None,
    scrub_pii: bool,
    redactions: Counter[str],
    stats_only: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    counters = Counter()
    records: list[dict[str, Any]] = []
    conn = open_ro_sqlite(db_path)
    cur = conn.cursor()
    cols = {r[1] for r in cur.execute("PRAGMA table_info(messages)").fetchall()}
    has_active = "active" in cols
    has_compacted = "compacted" in cols
    has_reasoning = "reasoning" in cols
    has_reasoning_content = "reasoning_content" in cols
    has_tc = "tool_calls" in cols
    has_tname = "tool_name" in cols
    has_tcid = "tool_call_id" in cols

    where_parts = ["m.role IN ('user', 'assistant', 'tool')"] if include_tool_outputs else ["m.role IN ('user', 'assistant')"]
    if has_active and not include_compacted:
        where_parts.append("m.active = 1")
    if has_compacted and not include_compacted:
        where_parts.append("COALESCE(m.compacted, 0) = 0")

    sel_fields = [
        "m.session_id",
        "m.role",
        "m.content",
        "m.reasoning" if has_reasoning else "NULL",
        "m.reasoning_content" if has_reasoning_content else "NULL",
        "m.tool_calls" if has_tc else "NULL",
        "m.tool_name" if has_tname else "NULL",
        "m.tool_call_id" if has_tcid else "NULL",
        "m.timestamp",
    ]
    sess_rows = cur.execute(
        "SELECT id, model, source, started_at, system_prompt FROM sessions"
    ).fetchall()
    sess_meta: dict[str, tuple[str, str, Any, str]] = {}
    for sid, mod, src, ts, sp in sess_rows:
        mod_s = str(mod or "unknown")
        if model_re and not model_re.search(mod_s):
            continue
        sess_meta[sid] = (mod_s, str(src or "unknown"), ts, str(sp or ""))

    if not sess_meta:
        conn.close()
        return [], dict(counters)

    by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    session_chars: Counter[str] = Counter()
    session_asst: Counter[str] = Counter()

    # Load metadata + lightweight counts first when stats_only, or scrub after truncation.
    # For --limit > 0, scrub is deferred until after stratified_sample in main() when defer_scrub=True!
    sql = f"SELECT {', '.join(sel_fields)} FROM messages m WHERE {' AND '.join(where_parts)} ORDER BY m.session_id, m.id"
    for sid, role, content, reas, reas_c, tc_raw, tname, tcid, ts in cur.execute(sql):
        if sid not in sess_meta:
            continue
        if max_session_chars > 0 and session_chars[sid] >= max_session_chars:
            counters["msgs_dropped_session_cap"] += 1
            continue

        msg: dict[str, Any] = {"role": role}
        text = str(content or "").strip()
        rtext = str(reas_c or reas or "").strip()
        has_substantive = False

        if role == "assistant":
            msg["content"] = text[:1] if stats_only else truncate(text, max_msg_chars)
            if rtext and not stats_only:
                msg["reasoning_content"] = truncate(rtext, max_msg_chars)
            parsed_tcs: list[dict[str, Any]] = []
            if tc_raw and len(str(tc_raw)) > 2:
                try:
                    tcs = json.loads(tc_raw)
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            fn = tc.get("function") or {}
                            if not isinstance(fn, dict):
                                continue
                            fname = sanitize_tool_name(str(fn.get("name") or tc.get("name") or "tool"))
                            fargs = fn.get("arguments", "")
                            if not isinstance(fargs, str):
                                fargs = json.dumps(fargs, ensure_ascii=False)
                            if not stats_only:
                                fargs = truncate(fargs, max_msg_chars)
                            item: dict[str, Any] = {
                                "type": "function",
                                "function": {"name": fname, "arguments": fargs},
                            }
                            call_id = tc.get("id") or tc.get("call_id")
                            if call_id:
                                item["id"] = str(call_id)[:64]
                            parsed_tcs.append(item)
                except Exception:
                    counters["bad_tool_calls_json"] += 1
            if parsed_tcs:
                msg["tool_calls"] = parsed_tcs
            if len(text) >= 20 or len(rtext) >= 20 or parsed_tcs:
                has_substantive = True
                session_asst[sid] += 1
                counters["asst_substantive"] += 1
            if not has_substantive and not text:
                continue
        elif role == "user":
            if not text:
                continue
            msg["content"] = text[:1] if stats_only else truncate(text, max_msg_chars)
            counters["user_msgs"] += 1
        elif role == "tool":
            if not include_tool_outputs:
                continue
            msg["content"] = text[:1] if stats_only else truncate(text, min(max_msg_chars, 4000))
            if tname:
                msg["name"] = sanitize_tool_name(str(tname))
            if tcid:
                msg["tool_call_id"] = str(tcid)[:64]
            counters["tool_msgs"] += 1

        char_est = len(text) + len(rtext) + len(str(tc_raw or ""))
        if max_session_chars > 0:
            char_est = min(char_est, max_msg_chars if max_msg_chars > 0 else char_est)
        session_chars[sid] += char_est
        by_session[sid].append(msg)

    conn.close()

    for sid, msgs in by_session.items():
        if session_asst[sid] < min_asst_turns:
            counters["sessions_skipped_min_asst"] += 1
            continue
        mod_s, src_s, ts, sp = sess_meta[sid]
        out_msgs = msgs
        if include_system and sp and not stats_only:
            out_msgs = [{"role": "system", "content": truncate(sp, 8000)}] + msgs
        counters["sessions_kept"] += 1
        if not stats_only:
            records.append(
                {
                    "id": f"hermes:{profile}:{sid}",
                    "source": "hermes",
                    "profile": profile,
                    "session_id": sid,
                    "session_source": src_s,
                    "model": mod_s,
                    "is_ling_target": "ling" in mod_s.lower(),
                    "timestamp": ts,
                    "asst_turns": session_asst[sid],
                    "char_count": session_chars[sid],
                    "messages": out_msgs,
                }
            )
        else:
            records.append(
                {
                    "source": "hermes",
                    "profile": profile,
                    "model": mod_s,
                    "is_ling_target": "ling" in mod_s.lower(),
                    "asst_turns": session_asst[sid],
                    "char_count": session_chars[sid],
                }
            )
    return records, dict(counters)


def load_alma_threads(
    db_path: str,
    *,
    include_tool_outputs: bool,
    max_msg_chars: int,
    max_session_chars: int,
    min_asst_turns: int,
    model_re: re.Pattern[str] | None,
    scrub_pii: bool,
    redactions: Counter[str],
    stats_only: bool,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    counters = Counter()
    records: list[dict[str, Any]] = []
    if not os.path.isfile(db_path):
        return [], {"missing_alma_db": 1}

    conn = open_ro_sqlite(db_path)
    cur = conn.cursor()
    threads: dict[str, tuple[str, Any]] = {}
    for tid, model, created_at in cur.execute("SELECT id, model, created_at FROM chat_threads"):
        mod_s = str(model or "unknown")
        if model_re and not model_re.search(mod_s):
            continue
        threads[tid] = (mod_s, created_at)

    by_thread: dict[str, list[dict[str, Any]]] = defaultdict(list)
    thread_chars: Counter[str] = Counter()
    thread_asst: Counter[str] = Counter()

    rows = cur.execute(
        "SELECT thread_id, message, timestamp, created_at, id FROM chat_messages ORDER BY thread_id, depth, timestamp, created_at, id"
    ).fetchall()
    conn.close()

    for tid, msg_json, _ts, _cat, _mid in rows:
        if tid not in threads:
            continue
        if max_session_chars > 0 and thread_chars[tid] >= max_session_chars:
            counters["msgs_dropped_session_cap"] += 1
            continue
        try:
            m = json.loads(msg_json)
        except Exception:
            counters["bad_alma_json"] += 1
            continue
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        parts = m.get("parts") or []
        texts: list[str] = []
        reasonings: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        if isinstance(parts, list):
            for pt in parts:
                if not isinstance(pt, dict):
                    continue
                ptype = str(pt.get("type") or "")
                if ptype == "text":
                    t = str(pt.get("text") or "").strip()
                    if t:
                        texts.append(t)
                elif ptype == "reasoning":
                    r = str(pt.get("text") or "").strip()
                    if r:
                        reasonings.append(r)
                elif ptype.startswith("tool-"):
                    raw_name = str(pt.get("toolName") or ptype[len("tool-"):])
                    tname = sanitize_tool_name(raw_name)
                    inp = pt.get("input") if "input" in pt else pt.get("rawInput", "")
                    if not isinstance(inp, str):
                        inp_s = json.dumps(inp, ensure_ascii=False)
                    else:
                        inp_s = inp
                    tcid = str(pt.get("toolCallId") or "")[:64]
                    tc_item: dict[str, Any] = {
                        "type": "function",
                        "function": {
                            "name": tname,
                            "arguments": "" if stats_only else truncate(scrub_text(inp_s, redactions, scrub_pii), max_msg_chars),
                        },
                    }
                    if tcid:
                        tc_item["id"] = tcid
                    tool_calls.append(tc_item)
                    if include_tool_outputs and pt.get("state") in ("output-available", "output-error"):
                        out_val = pt.get("output") if pt.get("state") == "output-available" else pt.get("errorText")
                        if out_val is not None:
                            out_s = out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False)
                            tr: dict[str, Any] = {
                                "role": "tool",
                                "name": tname,
                                "content": "" if stats_only else truncate(scrub_text(out_s, redactions, scrub_pii), min(max_msg_chars, 4000)),
                            }
                            if tcid:
                                tr["tool_call_id"] = tcid
                            tool_results.append(tr)

        full_text = "\n".join(texts).strip()
        full_reas = "\n".join(reasonings).strip()
        if role == "user":
            if not full_text:
                continue
            by_thread[tid].append(
                {
                    "role": "user",
                    "content": full_text[:1] if stats_only else truncate(scrub_text(full_text, redactions, scrub_pii), max_msg_chars),
                }
            )
            counters["user_msgs"] += 1
        else:
            if not full_text and not full_reas and not tool_calls:
                continue
            msg_out: dict[str, Any] = {
                "role": "assistant",
                "content": full_text[:1] if stats_only else truncate(scrub_text(full_text, redactions, scrub_pii), max_msg_chars),
            }
            if full_reas and not stats_only:
                msg_out["reasoning_content"] = truncate(scrub_text(full_reas, redactions, scrub_pii), max_msg_chars)
            if tool_calls:
                msg_out["tool_calls"] = tool_calls
            if len(full_text) >= 20 or len(full_reas) >= 20 or tool_calls:
                thread_asst[tid] += 1
                counters["asst_substantive"] += 1
            by_thread[tid].append(msg_out)
            if tool_results:
                by_thread[tid].extend(tool_results)
                counters["tool_msgs"] += len(tool_results)

        thread_chars[tid] += min(len(full_text), max_msg_chars if max_msg_chars > 0 else len(full_text)) + min(
            len(full_reas), max_msg_chars if max_msg_chars > 0 else len(full_reas)
        )

    for tid, msgs in by_thread.items():
        if thread_asst[tid] < min_asst_turns:
            counters["sessions_skipped_min_asst"] += 1
            continue
        mod_s, created_at = threads[tid]
        counters["sessions_kept"] += 1
        if not stats_only:
            records.append(
                {
                    "id": f"alma:{tid}",
                    "source": "alma",
                    "profile": "alma",
                    "session_id": tid,
                    "session_source": "alma",
                    "model": mod_s,
                    "is_ling_target": "ling" in mod_s.lower(),
                    "timestamp": created_at,
                    "asst_turns": thread_asst[tid],
                    "char_count": thread_chars[tid],
                    "messages": msgs,
                }
            )
        else:
            records.append(
                {
                    "source": "alma",
                    "profile": "alma",
                    "model": mod_s,
                    "is_ling_target": "ling" in mod_s.lower(),
                    "asst_turns": thread_asst[tid],
                    "char_count": thread_chars[tid],
                }
            )
    return records, dict(counters)


def stratified_sample(records: list[dict[str, Any]], limit: int, prioritize_ling: bool) -> list[dict[str, Any]]:
    if limit <= 0 or len(records) <= limit:
        return records
    chosen: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if prioritize_ling:
        for r in records:
            if r.get("is_ling_target") and len(chosen) < limit:
                chosen.append(r)
                seen_ids.add(r["id"])
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["id"] not in seen_ids:
            buckets[r["profile"]].append(r)
    # Prefer richer multi-turn conversations inside each bucket deterministically.
    for b in buckets.values():
        b.sort(key=lambda x: (-x["asst_turns"], -x["char_count"], x["id"]))
    keys = sorted(buckets.keys())
    idx = 0
    while len(chosen) < limit:
        progressed = False
        for k in keys:
            if idx < len(buckets[k]):
                chosen.append(buckets[k][idx])
                progressed = True
                if len(chosen) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return chosen


def audit_file(path: Path) -> tuple[bool, Counter[str]]:
    hits: Counter[str] = Counter()

    def _scan(text: str) -> None:
        if not text:
            return
        for name, pat in AUDIT_PATTERNS:
            if pat.search(text):
                hits[name] += 1

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for msg in row.get("messages") or []:
                _scan(str(msg.get("content") or ""))
                _scan(str(msg.get("reasoning_content") or ""))
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    _scan(str(fn.get("name") or ""))
                    _scan(str(fn.get("arguments") or ""))
    return (sum(hits.values()) == 0), hits


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export secret-scrubbed Hermes + Alma traces for DSpark distillation.")
    ap.add_argument("--hermes-root", default=DEFAULT_HERMES_ROOT)
    ap.add_argument("--alma-db", default=DEFAULT_ALMA_DB)
    ap.add_argument("--source", choices=("all", "hermes", "alma"), default="all")
    ap.add_argument("--output", default="", help="Output JSONL path (required unless --stats-only).")
    ap.add_argument("--limit", type=int, default=200, help="Max conversations to export (0 = all).")
    ap.add_argument("--exclude-profiles", default=",".join(DEFAULT_EXCLUDED_PROFILES))
    ap.add_argument("--include-private", action="store_true", help="Include freud/therapyconsult/voice-mia/sila/astrid.")
    ap.add_argument("--include-compacted", action="store_true", help="Include inactive/compacted Hermes messages.")
    ap.add_argument("--include-system", action="store_true", help="Include scrubbed Hermes system prompts (max 8k chars).")
    ap.add_argument("--no-tool-outputs", action="store_true", help="Exclude role=tool outputs (keep assistant tool_calls).")
    ap.add_argument("--no-scrub-pii", action="store_true", help="Disable email/phone scrubbing.")
    ap.add_argument("--max-msg-chars", type=int, default=12000)
    ap.add_argument("--max-session-chars", type=int, default=64000)
    ap.add_argument("--min-asst-turns", type=int, default=1)
    ap.add_argument("--model-filter", default="", help="Optional regex filter on session model name.")
    ap.add_argument("--prioritize-ling", action="store_true", default=True)
    ap.add_argument("--stats-only", action="store_true", help="Audit counts without writing JSONL.")
    return ap.parse_args()


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()
    if not args.stats_only and not args.output:
        print("ERROR: --output is required unless --stats-only is set", file=sys.stderr)
        return 2

    excluded = {p.strip() for p in args.exclude_profiles.split(",") if p.strip()}
    model_re = re.compile(args.model_filter, re.IGNORECASE) if args.model_filter else None
    redactions: Counter[str] = Counter()
    all_records: list[dict[str, Any]] = []
    source_counters: dict[str, dict[str, int]] = {}

    if args.source in ("all", "hermes"):
        for prof, db_path in iter_hermes_dbs(args.hermes_root, excluded, args.include_private):
            recs, cnt = load_hermes_sessions(
                prof,
                db_path,
                include_compacted=args.include_compacted,
                include_system=args.include_system,
                include_tool_outputs=not args.no_tool_outputs,
                max_msg_chars=args.max_msg_chars,
                max_session_chars=args.max_session_chars,
                min_asst_turns=args.min_asst_turns,
                model_re=model_re,
                scrub_pii=not args.no_scrub_pii,
                redactions=redactions,
                stats_only=args.stats_only,
            )
            all_records.extend(recs)
            source_counters[f"hermes:{prof}"] = cnt

    if args.source in ("all", "alma"):
        recs, cnt = load_alma_threads(
            args.alma_db,
            include_tool_outputs=not args.no_tool_outputs,
            max_msg_chars=args.max_msg_chars,
            max_session_chars=args.max_session_chars,
            min_asst_turns=args.min_asst_turns,
            model_re=model_re,
            scrub_pii=not args.no_scrub_pii,
            redactions=redactions,
            stats_only=args.stats_only,
        )
        all_records.extend(recs)
        source_counters["alma"] = cnt

    by_profile = Counter(r["profile"] for r in all_records)
    by_model = Counter(r["model"] for r in all_records)
    ling_sessions = sum(1 for r in all_records if r["is_ling_target"])
    ling_asst_turns = sum(r["asst_turns"] for r in all_records if r["is_ling_target"])
    total_asst_turns = sum(r["asst_turns"] for r in all_records)
    total_chars = sum(r["char_count"] for r in all_records)

    summary: dict[str, Any] = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stats_only": args.stats_only,
        "excluded_profiles": [] if args.include_private else sorted(excluded),
        "total_clean_sessions": len(all_records),
        "total_substantive_asst_turns": total_asst_turns,
        "total_chars": total_chars,
        "est_tokens_div4": total_chars // 4,
        "ling_sessions": ling_sessions,
        "ling_asst_turns": ling_asst_turns,
        "by_profile": dict(by_profile.most_common()),
        "top_models": dict(by_model.most_common(15)),
        "per_store": source_counters,
    }

    if args.stats_only:
        print(json.dumps(summary, indent=2))
        return 0

    # Deduplicate by message content hash before sampling.
    deduped: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    dup_count = 0
    for r in all_records:
        payload = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            dup_count += 1
            continue
        seen_hashes.add(h)
        r["content_sha256"] = h[:16]
        deduped.append(r)

    selected = stratified_sample(deduped, args.limit, args.prioritize_ling)
    scrub_pii = not args.no_scrub_pii
    for r in selected:
        for msg in r["messages"]:
            if isinstance(msg.get("content"), str) and msg["content"]:
                msg["content"] = scrub_text(msg["content"], redactions, scrub_pii)
            if isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"]:
                msg["reasoning_content"] = scrub_text(msg["reasoning_content"], redactions, scrub_pii)
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                    fn["arguments"] = scrub_text(fn["arguments"], redactions, scrub_pii)
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit_ok, audit_hits = audit_file(out_path)
    sel_by_profile = Counter(r["profile"] for r in selected)
    sel_chars = sum(r["char_count"] for r in selected)
    sel_asst = sum(r["asst_turns"] for r in selected)
    sel_ling = sum(1 for r in selected if r["is_ling_target"])

    summary.update(
        {
            "output_path": str(out_path),
            "output_bytes": out_path.stat().st_size,
            "duplicates_dropped": dup_count,
            "exported_sessions": len(selected),
            "exported_asst_turns": sel_asst,
            "exported_ling_sessions": sel_ling,
            "exported_chars": sel_chars,
            "exported_est_tokens_div4": sel_chars // 4,
            "exported_by_profile": dict(sel_by_profile.most_common()),
            "redactions": dict(redactions.most_common()),
            "secret_audit_passed": audit_ok,
            "secret_audit_hits": dict(audit_hits),
        }
    )
    manifest_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not audit_ok:
        print(f"ERROR: secret audit failed with hits: {dict(audit_hits)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
