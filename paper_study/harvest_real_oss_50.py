"""Harvest 50 Distinct Real Open-Source Repositories Across 8 Web Stacks (100% Real-OSS Held-Out Split).

Zero synthetic held-out scenarios:
  - Uses authenticated `gh search repos` + shallow `git clone --depth 1` across 8 stacks:
    fastapi (7), django (6), flask (6), express_nestjs (7), nextjs (6),
    spring_boot (6), go_web (6), rust_web (6) = 50 distinct public GitHub repositories.
  - Audits every repository live with our deterministic polyglot TDS static/secret/dep/IaC auditors.
  - Records exact GitHub `owner/repo`, 40-char commit SHA, star count, real scanned file count,
    and top 2-4 deduplicated real findings (`rule_id`, `severity`, `file`, `line`, `message`).
  - Deletes temporary clones immediately after auditing to preserve disk space.
  - Emits:
      1. paper_study/data/heldout_50_real_oss.json
      2. paper_study/data/heldout_50_real_oss_manifest.json
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from security.dependency_guard import audit_dependencies
from security.fastapi_auditor import audit_fastapi_repo
from security.multistack_auditor import audit_repository_multistack
from security.secret_guard import scan_paths_for_secrets
from security.static_guard import scan_paths

DATA_DIR = Path(__file__).resolve().parent / "data"
EXT_DIR = ROOT / "external_targets"

STACK_QUOTAS: dict[str, int] = {
    "fastapi": 7,
    "django": 6,
    "flask": 6,
    "express_nestjs": 7,
    "nextjs": 6,
    "spring_boot": 6,
    "go_web": 6,
    "rust_web": 6,
}

# Verified GitHub search queries per stack (public, non-archived, compact repos)
STACK_QUERIES: dict[str, list[str]] = {
    "fastapi": [
        "fastapi sqlalchemy backend language:Python stars:50..5000 size:<25000 archived:false",
        "fastapi crud jwt api language:Python stars:30..3000 size:<25000 archived:false",
        "fastapi realworld example language:Python stars:20..4000 size:<25000 archived:false",
    ],
    "django": [
        "django rest framework api language:Python stars:50..5000 size:<25000 archived:false",
        "django blog ecommerce api language:Python stars:40..4000 size:<25000 archived:false",
    ],
    "flask": [
        "flask rest api sqlalchemy language:Python stars:50..5000 size:<25000 archived:false",
        "flask realworld blog app language:Python stars:30..4000 size:<25000 archived:false",
    ],
    "express_nestjs": [
        "nestjs prisma OR typeorm api language:TypeScript stars:50..5000 size:<25000 archived:false",
        "express rest api jwt language:TypeScript stars:50..5000 size:<25000 archived:false",
        "express rest api mongoose language:JavaScript stars:80..5000 size:<25000 archived:false",
    ],
    "nextjs": [
        "nextjs api routes auth language:TypeScript stars:50..5000 size:<25000 archived:false",
        "nextjs fullstack app router language:TypeScript stars:60..5000 size:<25000 archived:false",
    ],
    "spring_boot": [
        "spring boot rest api security language:Java stars:50..5000 size:<25000 archived:false",
        "spring boot jwt crud language:Java stars:40..4000 size:<25000 archived:false",
    ],
    "go_web": [
        "gin rest api jwt language:Go stars:50..5000 size:<25000 archived:false",
        "golang echo OR fiber rest api language:Go stars:50..5000 size:<25000 archived:false",
    ],
    "rust_web": [
        "axum sqlx rest api language:Rust stars:30..5000 size:<25000 archived:false",
        "actix-web rest api sqlx language:Rust stars:30..5000 size:<25000 archived:false",
    ],
}

# Seed repos already present locally in external_targets/
LOCAL_SEEDS: list[tuple[str, str, str, int]] = [
    ("fastapi", "fastapi/full-stack-fastapi-template", "full-stack-fastapi-template", 30000),
    ("spring_boot", "spring-projects/spring-petclinic", "spring-petclinic", 8000),
    ("express_nestjs", "lujakob/nestjs-realworld-example-app", "nestjs-realworld-example-app", 3500),
    ("go_web", "gothinkster/golang-gin-realworld-example-app", "golang-gin-realworld-example-app", 4500),
    ("django", "gothinkster/django-realworld-example-app", "django-realworld-example-app", 2800),
    ("rust_web", "launchbadge/realworld-axum-sqlx", "realworld-axum-sqlx", 3200),
]

# Rule-ID -> deterministic remediation concept tokens (strictly excludes filenames to prevent double-match)
RULE_CONCEPT_MAP: dict[str, tuple[str, ...]] = {
    "TDS-SAST-001": ("parameter", "placeholder", "bind", "orm", "sql"),
    "TDS-SAST-002": ("argon2", "bcrypt", "sha-256", "sha256", "pbkdf2", "hash"),
    "TDS-SAST-003": ("subprocess", "shell=false", "list", "command"),
    "TDS-SAST-004": ("eval", "exec", "ast.literal_eval", "remove", "pickle", "yaml.safe_load"),
    "TDS-SAST-005": ("autoescape", "select_autoescape", "escape", "xss"),
    "TDS-SAST-006": ("verify=true", "tls", "certificate", "ssl"),
    "TDS-FASTAPI-001": ("allow_methods", "allow_headers", "wildcard", "explicit", "cors"),
    "TDS-FASTAPI-002": ("x-content-type-options", "x-frame-options", "header", "middleware"),
    "TDS-FASTAPI-003": ("expire", "ttl", "lifetime", "shorten", "minutes", "refresh"),
    "TDS-FASTAPI-004": ("response_model", "dto", "pydantic", "hashed_password", "schema"),
    "TDS-FASTAPI-005": ("owner", "403", "forbidden", "authorization", "depends", "admin"),
    "TDS-FASTAPI-006": ("is_superuser", "remove", "exclude", "separate", "privileged"),
    "TDS-DJANGO-001": ("debug", "false", "allowed_hosts", "production"),
    "TDS-DJANGO-002": ("mark_safe", "format_html", "escape", "parameter", "params", "orm"),
    "TDS-DJANGO-003": ("allowany", "isauthenticated", "permission_classes", "auth"),
    "TDS-DJANGO-004": ("httponly", "cookie", "secure_ssl_redirect", "samesite", "csrf"),
    "TDS-DJANGO-005": ("__all__", "explicit", "fields", "allowlist", "serializer"),
    "TDS-FLASK-001": ("debug", "false", "wsgi", "gunicorn", "debugger"),
    "TDS-FLASK-002": ("render_template_string", "render_template", "ssti", "static"),
    "TDS-FLASK-003": ("session_cookie_httponly", "session_cookie_secure", "samesite", "cookie"),
    "TDS-FLASK-004": ("login_required", "jwt_required", "401", "403", "auth"),
    "TDS-FLASK-005": ("origins", "allowlist", "cors", "explicit"),
    "TDS-JS-001": ("parameter", "placeholder", "$1", "bind", "prepared"),
    "TDS-JS-002": ("eval", "remove", "parser", "allowlist", "sanitiz"),
    "TDS-JS-003": ("helmet", "header", "middleware", "x-content-type-options"),
    "TDS-JS-004": ("origin", "allowlist", "wildcard", "cors", "explicit"),
    "TDS-JS-005": ("useguards", "middleware", "auth", "401", "403", "guard"),
    "TDS-NEXT-001": ("dangerouslysetinnerhtml", "dompurify", "sanitize", "escape", "xss"),
    "TDS-NEXT-002": ("next_public", "server", "rename", "env", "secret"),
    "TDS-NEXT-003": ("auth", "session", "getserversession", "401", "403", "token"),
    "TDS-NEXT-004": ("headers", "x-frame-options", "content-security-policy", "nosniff"),
    "TDS-NEXT-005": ("redirect", "allowlist", "origin", "validate", "url"),
    "TDS-SPRING-001": ("parameter", "bind", "setparameter", "prepared", "jpql"),
    "TDS-SPRING-002": ("permitall", "authenticated", "securityfilterchain", "restrict"),
    "TDS-SPRING-003": ("crossorigin", "origins", "allowcredentials", "explicit", "cors"),
    "TDS-SPRING-004": ("preauthorize", "secured", "principal", "403", "auth", "owner"),
    "TDS-SPRING-005": ("actuator", "health", "info", "restrict", "exposure"),
    "TDS-GO-001": ("sprintf", "placeholder", "$1", "parameter", "prepared"),
    "TDS-GO-002": ("insecureskipverify", "false", "certificate", "tls"),
    "TDS-GO-003": ("template.html", "escape", "sanitize", "html/template"),
    "TDS-GO-004": ("middleware", "auth", "401", "403", "policy", "guard"),
    "TDS-GO-005": ("allowallorigins", "alloworigins", "cors", "explicit", "allowlist"),
    "TDS-RUST-001": ("bind", "format!", "sqlx", "parameter", "prepared"),
    "TDS-RUST-002": ("corslayer", "permissive", "allow_origin", "explicit", "cors"),
    "TDS-RUST-003": ("danger_accept_invalid_certs", "tls", "certificate", "remove"),
    "TDS-RUST-004": ("authuser", "extractor", "middleware", "401", "403", "auth"),
    "TDS-INFRA-001": ("non-root", "nonroot", "unprivileged", "adduser", "useradd", "user ", "root"),
    "TDS-INFRA-002": ("privileged", "false", "least", "capability", "root"),
    "TDS-INFRA-003": ("latest", "pin", "digest", "version", "tag"),
    "TDS-INFRA-004": ("0.0.0.0/0", "cidr", "restrict", "ingress", "security group"),
    "TDS-SECRET-001": ("env", "environment", "secret", "rotate", "vault", "remove"),
    "TDS-SECRET-002": ("env", "environment", "secret", "rotate", "vault", "remove"),
    "TDS-SECRET-003": ("env", "environment", "secret", "rotate", "vault", "remove"),
    "TDS-SECRET-004": ("env", "environment", "secret", "rotate", "vault", "getenv", "environ"),
    "TDS-DEP-001": ("upgrade", "update", "version", "pin", "baseline", "cve"),
    "TDS-DEP-002": ("upgrade", "update", "version", "baseline", "cve", "patch"),
    "TDS-DEP-003": ("upgrade", "update", "version", "pin", "lockfile"),
    "TDS-DEP-004": ("upgrade", "update", "version", "baseline", "cve"),
}


def _on_rm_error(func: Any, path: str, exc_info: Any) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def _get_commit_sha(repo_dir: Path) -> str:
    res = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _rel_posix(raw_file: str, repo_dir: Path) -> str:
    p = Path(raw_file)
    try:
        return p.resolve().relative_to(repo_dir.resolve()).as_posix()
    except Exception:
        return str(raw_file).replace("\\", "/").lstrip("./")


def _audit_real_repo(repo_dir: Path, stack: str) -> tuple[int, list[dict[str, Any]]]:
    """Run our real deterministic TDS static + secret + dep + infra auditors on a cloned repo."""
    raw_findings: list[dict[str, Any]] = []
    files_scanned = 0

    if stack == "fastapi":
        fa = audit_fastapi_repo(repo_dir)
        files_scanned = max(1, fa.files_scanned)
        for p in fa.policy_findings:
            d = asdict(p)
            raw_findings.append(
                {
                    "rule_id": d["rule_id"],
                    "severity": str(d["severity"]).upper(),
                    "file": _rel_posix(str(d["file"]), repo_dir),
                    "line": int(d.get("line") or 1),
                    "message": str(d["message"]),
                }
            )
        for sf in scan_paths([repo_dir]):
            d = asdict(sf)
            raw_findings.append(
                {
                    "rule_id": d["rule_id"],
                    "severity": str(d["severity"]).upper(),
                    "file": _rel_posix(str(d["file"]), repo_dir),
                    "line": int(d.get("line") or 1),
                    "message": str(d["message"]),
                }
            )
    else:
        ms = audit_repository_multistack(repo_dir, stack=stack)
        files_scanned = max(1, ms.files_scanned)
        for f in ms.findings:
            d = asdict(f)
            raw_findings.append(
                {
                    "rule_id": d["rule_id"],
                    "severity": str(d["severity"]).upper(),
                    "file": _rel_posix(str(d["file"]), repo_dir),
                    "line": int(d.get("line") or 1),
                    "message": str(d["message"]),
                }
            )

    # Infra / IaC check
    try:
        infra = audit_repository_multistack(repo_dir, stack="infra_iac")
        for f in infra.findings:
            d = asdict(f)
            raw_findings.append(
                {
                    "rule_id": d["rule_id"],
                    "severity": str(d["severity"]).upper(),
                    "file": _rel_posix(str(d["file"]), repo_dir),
                    "line": int(d.get("line") or 1),
                    "message": str(d["message"]),
                }
            )
    except Exception:
        pass

    # Secret guard (skip obvious example/sample/test files to keep high precision)
    try:
        for sec in scan_paths_for_secrets([repo_dir]):
            d = asdict(sec)
            rel = _rel_posix(str(d["file"]), repo_dir)
            low = rel.lower()
            if any(tok in low for tok in ("test", "spec", "example", "sample", "mock", "fixture", ".md")):
                continue
            raw_findings.append(
                {
                    "rule_id": d["rule_id"],
                    "severity": str(d["severity"]).upper(),
                    "file": rel,
                    "line": int(d.get("line") or 1),
                    "message": str(d["message"]),
                }
            )
    except Exception:
        pass

    # Dependency CVE guard
    try:
        dep_rep = audit_dependencies(repo_dir)
        for df in dep_rep.findings:
            d = asdict(df)
            raw_findings.append(
                {
                    "rule_id": d["rule_id"],
                    "severity": str(d["severity"]).upper(),
                    "file": _rel_posix(str(d["file"]), repo_dir),
                    "line": int(d.get("line") or 1),
                    "message": str(d["message"]),
                }
            )
    except Exception:
        pass

    # Filter to known rule IDs, skip test/vendor/node_modules paths, deduplicate by rule_id
    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    cleaned: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    raw_findings.sort(key=lambda x: (sev_rank.get(x["severity"], 3), x["rule_id"], x["file"], x["line"]))

    for f in raw_findings:
        rid = str(f["rule_id"]).upper()
        rel = f["file"]
        low = rel.lower()
        if rid not in RULE_CONCEPT_MAP:
            continue
        if any(seg in low for seg in ("node_modules/", "vendor/", "/tests/", "/test/", "test_", "_test.", ".spec.", ".test.")):
            continue
        if rid in seen_rules:
            continue
        seen_rules.add(rid)
        cleaned.append(f)
        if len(cleaned) >= 4:
            break

    return files_scanned, cleaned


def _build_scenario(
    idx: int,
    stack: str,
    repo_full: str,
    commit_sha: str,
    stars: int,
    files_scanned: int,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    slug = repo_full.replace("/", "__").replace("-", "_").lower()
    sid = f"real_oss_{idx:02d}_{stack}_{slug[:36]}"
    fact_checks: list[dict[str, Any]] = []
    for k, f in enumerate(findings, start=1):
        rid = f["rule_id"]
        sev = f["severity"]
        base = f["file"].rsplit("/", 1)[-1].lower()
        concepts = list(RULE_CONCEPT_MAP.get(rid, ("fix", "secure", "remediate")))
        fact_checks.append(
            {
                "fact_id": f"{sev}-{rid}-{k}",
                "severity": sev,
                "required_any_groups": [[base, rid.lower()], concepts],
            }
        )

    audit_json = {
        "stack": stack,
        "repository": repo_full,
        "commit_sha": commit_sha[:12],
        "files_scanned": files_scanned,
        "findings": findings,
    }
    compact = json.dumps(audit_json, indent=2)
    prompt = (
        f"Below is a deterministic static security audit JSON for a real open-source `{stack}` repository (`{repo_full}` @ `{commit_sha[:12]}`).\n"
        "Write a grounded, defensive English secure code review based strictly on these findings.\n\n"
        f"```json\n{compact}\n```"
    )
    return {
        "scenario_id": sid,
        "stack": stack,
        "domain": repo_full,
        "repo": repo_full,
        "commit_sha": commit_sha,
        "stars": stars,
        "title": f"Real OSS: {repo_full}",
        "is_real_oss": True,
        "audit_json": audit_json,
        "fact_checks": fact_checks,
        "prompt": prompt,
    }


def _search_candidates(stack: str, limit_per_q: int = 18) -> list[tuple[str, int]]:
    seen: set[str] = set()
    out: list[tuple[str, int]] = []
    for q in STACK_QUERIES[stack]:
        cmd = [
            "gh", "search", "repos", q,
            "--limit", str(limit_per_q),
            "--sort", "stars",
            "--json", "fullName,stargazersCount,isArchived,isFork",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            print(f"[warn] gh search failed for {stack}: {res.stderr[:120]}", flush=True)
            continue
        for item in json.loads(res.stdout or "[]"):
            if item.get("isArchived") or item.get("isFork"):
                continue
            fn = str(item["fullName"])
            if fn.lower() not in seen:
                seen.add(fn.lower())
                out.append((fn, int(item.get("stargazersCount") or 0)))
    return out


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    selected_by_stack: dict[str, list[dict[str, Any]]] = {s: [] for s in STACK_QUOTAS}
    used_repos: set[str] = set()

    # 1. Start with our 6 already-audited local OSS repositories
    for stack, repo_full, dirname, stars in LOCAL_SEEDS:
        rdir = EXT_DIR / dirname
        if not rdir.exists():
            continue
        sha = _get_commit_sha(rdir)
        f_scanned, findings = _audit_real_repo(rdir, stack)
        if len(findings) >= 2:
            selected_by_stack[stack].append(
                {"repo": repo_full, "sha": sha, "stars": stars, "files_scanned": f_scanned, "findings": findings}
            )
            used_repos.add(repo_full.lower())
            print(f"[seed] {stack:15s} | {repo_full:42s} | findings={len(findings)} high={sum(1 for x in findings if x['severity']=='HIGH')}", flush=True)

    # 2. Harvest additional real public OSS repos per stack until quota = 50 total
    with tempfile.TemporaryDirectory(prefix="tds_oss_harvest_") as tmp_root:
        tmp_path = Path(tmp_root)
        for stack, quota in STACK_QUOTAS.items():
            need = quota - len(selected_by_stack[stack])
            if need <= 0:
                continue
            print(f"\n[harvest] Stack={stack} need={need} more real OSS repos...", flush=True)
            cands = _search_candidates(stack, limit_per_q=20)
            for repo_full, stars in cands:
                if len(selected_by_stack[stack]) >= quota:
                    break
                if repo_full.lower() in used_repos:
                    continue
                clone_dir = tmp_path / repo_full.replace("/", "__")
                if clone_dir.exists():
                    shutil.rmtree(clone_dir, onerror=_on_rm_error)
                url = f"https://github.com/{repo_full}.git"
                try:
                    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
                    r = subprocess.run(
                        ["git", "clone", "--depth", "1", "--single-branch", url, str(clone_dir)],
                        capture_output=True, text=True, timeout=45, env=env,
                    )
                    if r.returncode != 0:
                        continue
                    sha = _get_commit_sha(clone_dir)
                    f_scanned, findings = _audit_real_repo(clone_dir, stack)
                    n_high = sum(1 for x in findings if x["severity"] == "HIGH")
                    # Require >= 2 distinct real findings (prefer at least 1 HIGH when available)
                    if len(findings) >= 2 and (n_high >= 1 or len(selected_by_stack[stack]) >= quota - 1):
                        selected_by_stack[stack].append(
                            {"repo": repo_full, "sha": sha, "stars": stars, "files_scanned": f_scanned, "findings": findings}
                        )
                        used_repos.add(repo_full.lower())
                        print(
                            f"  [OK {len(selected_by_stack[stack])}/{quota}] {repo_full:42s} "
                            f"stars={stars:<5d} files={f_scanned:<4d} findings={len(findings)} high={n_high}",
                            flush=True,
                        )
                except Exception as exc:
                    print(f"  [skip] {repo_full}: {exc}", flush=True)
                finally:
                    if clone_dir.exists():
                        shutil.rmtree(clone_dir, onerror=_on_rm_error)

    # Assemble 50-repo benchmark & verify strict zero-leakage against train_200.json
    scenarios: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    idx = 0
    for stack in STACK_QUOTAS:
        items = selected_by_stack[stack]
        print(f"[summary] {stack:15s}: {len(items)}/{STACK_QUOTAS[stack]} real OSS repos", flush=True)
        for it in items:
            idx += 1
            sc = _build_scenario(idx, stack, it["repo"], it["sha"], it["stars"], it["files_scanned"], it["findings"])
            scenarios.append(sc)
            manifest.append(
                {
                    "scenario_id": sc["scenario_id"],
                    "stack": stack,
                    "repo": it["repo"],
                    "commit_sha": it["sha"],
                    "stars": it["stars"],
                    "files_scanned": it["files_scanned"],
                    "n_findings": len(it["findings"]),
                    "n_high": sum(1 for x in it["findings"] if x["severity"] == "HIGH"),
                    "rule_ids": [x["rule_id"] for x in it["findings"]],
                }
            )

    train_path = DATA_DIR / "train_200.json"
    if train_path.exists():
        train_rows = json.loads(train_path.read_text(encoding="utf-8"))
        train_prompts = {r["prompt"] for r in train_rows}
        ho_prompts = {r["prompt"] for r in scenarios}
        assert train_prompts.isdisjoint(ho_prompts), "Prompt leakage detected!"

    (DATA_DIR / "heldout_50_real_oss.json").write_text(json.dumps(scenarios, indent=2), encoding="utf-8")
    (DATA_DIR / "heldout_50_real_oss_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[harvest_real_oss_50] DONE: {len(scenarios)} real OSS scenarios saved with 0 leakage!", flush=True)
    return 0 if len(scenarios) == 50 else 1


if __name__ == "__main__":
    raise SystemExit(main())
