#!/usr/bin/env python3
"""
Strip credentials and instance-specific IDs from an n8n export before committing.

    python sanitize_workflow.py ~/Downloads/my-export.json workflow/lead-qualification-engine.json

n8n exports include a `credentials` block (credential id + name) on every node
that uses one. That is not the secret itself, but it leaks your instance's
credential inventory -- and if you ever pasted a token directly into a node
parameter instead of using $env, the token IS in there.

This also scans for common token shapes and refuses to write if it finds one.
"""
import json, re, sys

TOKEN_PATTERNS = [
    (r"sk-[A-Za-z0-9_-]{20,}",        "OpenAI key"),
    (r"xox[baprs]-[A-Za-z0-9-]{10,}", "Slack token"),
    (r"ghp_[A-Za-z0-9]{20,}",         "GitHub PAT"),
    (r"pit-[a-f0-9-]{30,}",           "GHL Private Integration Token"),
    (r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}", "JWT"),
    (r"AKIA[0-9A-Z]{16}",             "AWS access key"),
    (r"AIza[0-9A-Za-z_-]{35}",        "Google API key"),
]

def main(src, dst):
    wf = json.load(open(src))
    stripped = []
    for node in wf.get("nodes", []):
        if node.pop("credentials", None) is not None:
            stripped.append(node["name"])
        node.pop("webhookId", None)          # instance-specific
    for k in ("id", "versionId", "meta", "shared", "createdAt", "updatedAt"):
        wf.pop(k, None)
    wf["active"] = False                      # never import as live

    blob = json.dumps(wf, indent=2)
    findings = [(lbl, m) for pat, lbl in TOKEN_PATTERNS
                for m in re.findall(pat, blob)]
    if findings:
        print("REFUSING TO WRITE — secrets found in the export:")
        for lbl, m in findings:
            print(f"  {lbl}: {m[:12]}...")
        print("\nReplace them with {{ $env.VAR_NAME }} in n8n, re-export, retry.")
        sys.exit(1)

    open(dst, "w").write(blob + "\n")
    print(f"clean -> {dst}")
    print(f"stripped credential blocks from {len(stripped)} node(s): {stripped or 'none'}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
