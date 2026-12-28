#!/usr/bin/env python3
"""Point Alma, GBrain and the LiteLLM bridge at the model's real name.

    python3 rename.py plan     show what would change
    python3 rename.py apply    back up, then change

The old IDs stay usable: the relay maps any of them to whatever is being served,
and Alma keeps them listed so chats already pinned to them still open.
Backups go to ~/nemochonk-rename-backup/. No keys are read into output.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request

OLD, NEW = "GLM-5.3-Flash-EXL3", os.environ.get("RENAME_NEW", "NemoChonk-Flash-422B")
HOME = os.path.expanduser("~")
BACKUP = os.path.join(HOME, "nemochonk-rename-backup")
ALMA = "http://localhost:23001"
DB = "postgresql://agent@127.0.0.1:5434/gbrain_lifeos"
APPLY = sys.argv[1:] == ["apply"]


def backup(path):
    dest = os.path.join(BACKUP, path.replace(HOME, "").strip("/").replace("/", "__"))
    if not os.path.exists(dest):
        shutil.copy2(path, dest)


def edit(rel, pairs):
    path = os.path.join(HOME, rel)
    text = open(path).read()
    new = text
    for a, b in pairs:
        new = new.replace(a, b)
    print(f"{rel}: {'change' if new != text else 'no change'}")
    if APPLY and new != text:
        backup(path)
        open(path, "w").write(new)


def api(method, path, body=None):
    req = urllib.request.Request(ALMA + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def save(name, obj):
    with open(os.open(os.path.join(BACKUP, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump(obj, f)


def gbrain():
    # File plane: only the "provider:model" values.
    edit(".gbrain/config.json", [(f':{OLD}"', f':{NEW}"')])
    # DB plane.
    rows = subprocess.run(["psql", "-X", DB, "-Atc",
                           f"select key, value from config where value like '%:{OLD}' order by 1"],
                          capture_output=True, text=True, check=True).stdout.split("\n")
    rows = [r.split("|", 1) for r in rows if r]
    print(f"gbrain database: {len(rows)} settings")
    if APPLY and rows:
        if not os.path.exists(os.path.join(BACKUP, "gbrain-db-config.json")):
            save("gbrain-db-config.json", rows)
        env = dict(os.environ, PATH=f"{HOME}/.local/bin:{HOME}/.bun/bin:" + os.environ["PATH"])
        for key, value in rows:
            subprocess.run(["gbrain", "config", "set", key, value.replace(OLD, NEW)],
                           check=True, env=env, stdout=subprocess.DEVNULL, timeout=120)


def bridge():
    rel = ".hermes/litellm-anthropic-bridge.yaml"
    path = os.path.join(HOME, rel)
    text = open(path).read()
    block = re.search(rf'  - model_name: "{OLD}"\n(?:    .*\n)+', text)
    if block and f'model_name: "{NEW}"' not in text:
        print(f"{rel}: add {NEW} entry, keep {OLD}")
        if APPLY:
            backup(path)
            new_block = block.group(0).replace(OLD, NEW)
            open(path, "w").write(text[:block.start()] + new_block + block.group(0) + text[block.end():])
            subprocess.run(["launchctl", "kickstart", "-k",
                            f"gui/{os.getuid()}/com.litellm.anthropic-bridge"], check=True)
    else:
        print(f"{rel}: no change")
    edit(".hermes/scripts/lane_watcher.py",
         [(f"GBRAIN_MODEL = '{OLD}'", f"GBRAIN_MODEL = '{NEW}'"),
          ("if 'glm-5.3' in m.lower()]", "if 'glm-5.3' in m.lower() or 'nemochonk' in m.lower()]")])


def alma():
    listed = api("GET", "/api/providers")
    listed = listed if isinstance(listed, list) else listed["providers"]
    provider = next(p for p in listed if p["id"] == "spark3-local")
    caps = {"streaming": True, "functionCalling": True, "jsonMode": True, "reasoning": True,
            "vision": True, "imageOutput": False, "contextWindow": 262144, "maxOutputTokens": 32768}
    entries = [m for m in provider["availableModels"] if m["id"] != NEW]
    for m in entries:
        if m["id"] in (OLD, "Ling-3.3-flash"):
            m["name"] = f"{NEW} (old ID {m['id']})"
    entries.insert(0, {"id": NEW, "name": NEW, "isManual": True,
                       "capabilities": caps, "capabilityOverrides": caps})
    ids = [NEW] + [m for m in provider["models"] if m != NEW]
    print(f"alma provider spark3-local: models {ids}")
    settings = api("GET", "/api/settings")
    print(f"alma tool model: {settings['toolModel']['model']} -> spark3-local:{NEW}")
    jobs = json.loads(subprocess.run(["alma", "cron", "list", "--json"], capture_output=True,
                                     text=True, check=True).stdout)
    jobs = jobs if isinstance(jobs, list) else jobs["jobs"]
    pinned = [j for j in jobs if (j.get("payload") or {}).get("model") == f"spark3-local:{OLD}"]
    print(f"alma cron jobs on the old name: {len(pinned)}")
    if APPLY:
        if not os.path.exists(os.path.join(BACKUP, "alma-settings.json")):
            save("alma-settings.json", settings)
            save("alma-provider.json", {k: v for k, v in provider.items() if k.lower() != "apikey"})
            save("alma-cron.json", jobs)
        # A partial provider update keeps the stored key and the other fields.
        api("PUT", "/api/providers/spark3-local",
            {"name": f"Spark Local ({NEW})", "models": ids, "availableModels": entries})
        settings["toolModel"]["model"] = f"spark3-local:{NEW}"
        api("PUT", "/api/settings", settings)
        for j in pinned:
            subprocess.run(["alma", "cron", "update", j["id"], "--model", f"spark3-local:{NEW}"],
                           check=True, stdout=subprocess.DEVNULL, timeout=60)


def files():
    edit(".hermes/scripts/alerts/alerts.py", [(f'"spark3-local:{OLD}"', f'"spark3-local:{NEW}"')])
    edit(".hermes/routes/local-ai.json", [(f'_model": "{OLD}"', f'_model": "{NEW}"')])
    edit(".config/alma/skills/social-stills-studio/scripts/frontier_gate.py",
         [(f'model="{OLD}"', f'model="{NEW}"')])


if APPLY:
    os.makedirs(BACKUP, mode=0o700, exist_ok=True)
for step in (alma, bridge, gbrain, files):
    step()
