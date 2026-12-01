"""Deterministic Dependency & Supply-Chain Guard + SBOM Inventory (OWASP A06, $0 offline).

Audits Python (`pyproject.toml`, `requirements*.txt`), Node.js (`package.json`), and
Maven (`pom.xml`) manifests for:
  - TDS-DEP-001 (MEDIUM): Wildcard / unpinned / floating dependencies
  - TDS-DEP-002 (HIGH)  : Known insecure/deprecated packages or outdated vulnerable baselines
  - TDS-DEP-003 (LOW)   : Missing reproducible lockfile (`uv.lock`, `package-lock.json`, etc.)
  - TDS-DEP-004 (HIGH)  : Insecure HTTP transport (`http://` or `--trusted-host`) in dependency specs
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git",
    ".venv",
    ".venv-external",
    ".venv-dpo",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    "target",
    "models",
    "external_targets",
}

# Minimum safe baseline versions for commonly targeted packages (offline deterministic floor)
SAFE_MIN_VERSIONS: dict[tuple[str, str], tuple[tuple[int, ...], str]] = {
    ("python", "pyyaml"): ((5, 4, 0), "PyYAML < 5.4 allows unsafe yaml.load execution (CVE-2020-14343)."),
    ("python", "cryptography"): ((41, 0, 0), "cryptography < 41.0 contains multiple OpenSSL/TLS CVEs."),
    ("python", "urllib3"): ((1, 26, 18), "urllib3 < 1.26.18 has redirect/cookie leakage vulnerabilities."),
    ("python", "fastapi"): ((0, 109, 1), "FastAPI < 0.109.1 is affected by ReDoS in multipart parsing."),
    ("python", "flask"): ((2, 3, 2), "Flask < 2.3.2 has session cookie caching disclosure (CVE-2023-30861)."),
    ("python", "django"): ((4, 2, 0), "Django < 4.2 is end-of-life and lacks security patches."),
    ("python", "pyjwt"): ((2, 4, 0), "PyJWT < 2.4 has key confusion vulnerabilities (CVE-2022-29217)."),
    ("npm", "express"): ((4, 19, 0), "Express < 4.19 has open-redirect vulnerabilities (CVE-2024-29041)."),
    ("npm", "next"): ((14, 2, 10), "Next.js < 14.2.10 has SSRF / middleware auth bypass advisories."),
    ("npm", "jsonwebtoken"): ((9, 0, 0), "jsonwebtoken < 9.0 has insecure default/verification CVEs."),
    ("npm", "lodash"): ((4, 17, 21), "lodash < 4.17.21 has prototype pollution & command injection CVEs."),
    ("maven", "spring-boot-starter-parent"): ((3, 0, 0), "Spring Boot < 3.0 is outside OSS security support."),
    ("go", "github.com/gin-gonic/gin"): ((1, 9, 1), "Gin < 1.9.1 has Content-Type / header validation vulnerabilities."),
    ("go", "golang.org/x/crypto"): ((0, 17, 0), "golang.org/x/crypto < 0.17.0 is affected by Terrapin SSH (CVE-2023-48795)."),
    ("go", "golang.org/x/net"): ((0, 23, 0), "golang.org/x/net < 0.23.0 has HTTP/2 continuation flood CVEs."),
    ("cargo", "actix-web"): ((4, 5, 0), "actix-web < 4.5.0 has older HTTP parsing advisories."),
    ("cargo", "axum"): ((0, 7, 0), "axum < 0.7.0 is on older hyper 0.14 stack."),
    ("nuget", "newtonsoft-json"): ((13, 0, 1), "Newtonsoft.Json < 13.0.1 is vulnerable to DoS via deep nesting."),
    ("nuget", "system-identitymodel-tokens-jwt"): ((7, 0, 0), "System.IdentityModel.Tokens.Jwt < 7.0 lacks latest token hardening."),
    ("bundler", "rails"): ((7, 0, 0), "Rails < 7.0 is outside active security maintenance."),
    ("bundler", "rack"): ((2, 2, 8), "Rack < 2.2.8 has ReDoS and header parsing CVEs."),
    ("composer", "laravel/framework"): ((10, 0, 0), "Laravel < 10.0 is outside active security maintenance."),
}

DEPRECATED_INSECURE_PACKAGES: dict[tuple[str, str], str] = {
    ("python", "pycrypto"): "pycrypto is unmaintained and vulnerable; migrate to pycryptodome or cryptography.",
    ("python", "python-jose"): "python-jose has unmaintained cryptography dependencies; prefer PyJWT.",
    ("npm", "request"): "request is deprecated; migrate to native fetch or undici.",
}

PYTHON_REQ_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]+\])?\s*(.*)$")
VERSION_NUM_RE = re.compile(r"(\d+(?:\.\d+){0,3})")


@dataclass(frozen=True)
class DependencyComponent:
    ecosystem: str
    name: str
    spec: str
    file: str
    line: int


@dataclass(frozen=True)
class DependencyFinding:
    rule_id: str
    severity: str
    file: str
    line: int
    message: str


@dataclass
class DependencyAuditReport:
    target_root: str
    manifests_scanned: list[str] = field(default_factory=list)
    lockfiles_detected: list[str] = field(default_factory=list)
    components: list[DependencyComponent] = field(default_factory=list)
    findings: list[DependencyFinding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_root": self.target_root,
            "manifests_scanned": self.manifests_scanned,
            "lockfiles_detected": self.lockfiles_detected,
            "component_count": len(self.components),
            "components": [asdict(c) for c in self.components],
            "findings": [asdict(f) for f in self.findings],
        }


def _parse_version_tuple(spec: str) -> tuple[int, ...] | None:
    m = VERSION_NUM_RE.search(spec)
    if not m:
        return None
    parts = [int(p) for p in m.group(1).split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def _normalize_pkg(name: str) -> str:
    cleaned = name.strip().lower()
    if "/" in cleaned:
        return cleaned
    return re.sub(r"[-_.]+", "-", cleaned)


def _check_component(comp: DependencyComponent, findings: list[DependencyFinding]) -> None:
    norm = _normalize_pkg(comp.name)
    spec_clean = comp.spec.strip()

    if "http://" in spec_clean.lower():
        findings.append(
            DependencyFinding(
                rule_id="TDS-DEP-004",
                severity="HIGH",
                file=comp.file,
                line=comp.line,
                message=f"Dependency '{comp.name}' uses insecure plaintext http:// transport ({spec_clean}).",
            )
        )

    if not spec_clean or spec_clean in {"*", "latest", "x", "X"} or ".*" in spec_clean:
        findings.append(
            DependencyFinding(
                rule_id="TDS-DEP-001",
                severity="MEDIUM",
                file=comp.file,
                line=comp.line,
                message=f"Unpinned or wildcard dependency '{comp.name}' ({spec_clean or 'no constraint'}). Pin a minimum safe version.",
            )
        )

    dep_msg = DEPRECATED_INSECURE_PACKAGES.get((comp.ecosystem, norm))
    if dep_msg:
        findings.append(
            DependencyFinding(
                rule_id="TDS-DEP-002",
                severity="HIGH",
                file=comp.file,
                line=comp.line,
                message=f"Deprecated/insecure package '{comp.name}': {dep_msg}",
            )
        )

    floor = SAFE_MIN_VERSIONS.get((comp.ecosystem, norm))
    if floor:
        min_ver, reason = floor
        parsed = _parse_version_tuple(spec_clean)
        if parsed is not None and parsed < min_ver:
            findings.append(
                DependencyFinding(
                    rule_id="TDS-DEP-002",
                    severity="HIGH",
                    file=comp.file,
                    line=comp.line,
                    message=f"Package '{comp.name}' ({spec_clean}) is below safe baseline {'.'.join(map(str, min_ver))}: {reason}",
                )
            )


def _audit_pyproject(path: Path, rel: str, report: DependencyAuditReport) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return
    project = data.get("project") or {}
    deps: list[str] = list(project.get("dependencies") or [])
    for opt_list in (project.get("optional-dependencies") or {}).values():
        if isinstance(opt_list, list):
            deps.extend(opt_list)

    lines = text.splitlines()
    for raw_dep in deps:
        if not isinstance(raw_dep, str):
            continue
        m = PYTHON_REQ_RE.match(raw_dep.split(";")[0].strip())
        if not m:
            continue
        name, spec = m.group(1), m.group(2).strip()
        lineno = next((i for i, ln in enumerate(lines, 1) if name in ln), 1)
        comp = DependencyComponent("python", name, spec, rel, lineno)
        report.components.append(comp)
        _check_component(comp, report.findings)


def _audit_requirements(path: Path, rel: str, report: DependencyAuditReport) -> None:
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "--trusted-host" in line or "http://" in line.lower():
            report.findings.append(
                DependencyFinding(
                    rule_id="TDS-DEP-004",
                    severity="HIGH",
                    file=rel,
                    line=lineno,
                    message="Insecure pip flag or plaintext http:// index detected in requirements file.",
                )
            )
            continue
        if line.startswith("-"):
            continue
        m = PYTHON_REQ_RE.match(line.split(";")[0].strip())
        if not m:
            continue
        comp = DependencyComponent("python", m.group(1), m.group(2).strip(), rel, lineno)
        report.components.append(comp)
        _check_component(comp, report.findings)


def _audit_package_json(path: Path, rel: str, report: DependencyAuditReport) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return
    lines = text.splitlines()
    for section in ("dependencies", "devDependencies"):
        block = data.get(section)
        if not isinstance(block, dict):
            continue
        for name, spec in block.items():
            lineno = next((i for i, ln in enumerate(lines, 1) if f'"{name}"' in ln), 1)
            comp = DependencyComponent("npm", str(name), str(spec), rel, lineno)
            report.components.append(comp)
            _check_component(comp, report.findings)


def _audit_pom_xml(path: Path, rel: str, report: DependencyAuditReport) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        root = ET.fromstring(text)  # Local manifest inspection only
    except ET.ParseError:
        return
    lines = text.splitlines()
    has_bom_parent = any(
        elem.tag.rsplit("}", 1)[-1] in {"parent", "dependencyManagement"} for elem in root.iter()
    )
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in {"parent", "dependency"}:
            artifact = version = ""
            for child in elem:
                ctag = child.tag.rsplit("}", 1)[-1]
                if ctag == "artifactId" and child.text:
                    artifact = child.text.strip()
                elif ctag == "version" and child.text:
                    version = child.text.strip()
            if artifact:
                lineno = next((i for i, ln in enumerate(lines, 1) if artifact in ln), 1)
                if version:
                    spec = version
                elif tag == "dependency" and has_bom_parent:
                    spec = "bom-managed"
                else:
                    spec = "*"
                comp = DependencyComponent("maven", artifact, spec, rel, lineno)
                report.components.append(comp)
                if spec != "bom-managed":
                    _check_component(comp, report.findings)


def _audit_go_mod(path: Path, rel: str, report: DependencyAuditReport) -> None:
    in_block = False
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("require ("):
            in_block = True
            continue
        if in_block and line == ")":
            in_block = False
            continue
        if line.startswith("require "):
            line = line[len("require ") :].strip()
        elif not in_block:
            continue
        parts = line.split()
        if len(parts) >= 2:
            comp = DependencyComponent("go", parts[0], parts[1], rel, lineno)
            report.components.append(comp)
            _check_component(comp, report.findings)


def _audit_cargo_toml(path: Path, rel: str, report: DependencyAuditReport) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return
    lines = text.splitlines()
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        block = data.get(section)
        if not isinstance(block, dict):
            continue
        for name, val in block.items():
            spec = val if isinstance(val, str) else (str(val.get("version", "*")) if isinstance(val, dict) else "*")
            lineno = next((i for i, ln in enumerate(lines, 1) if name in ln), 1)
            comp = DependencyComponent("cargo", str(name), spec, rel, lineno)
            report.components.append(comp)
            _check_component(comp, report.findings)


def _audit_csproj(path: Path, rel: str, report: DependencyAuditReport) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return
    lines = text.splitlines()
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "PackageReference":
            name = elem.attrib.get("Include") or elem.attrib.get("Update") or ""
            version = elem.attrib.get("Version") or ""
            if name:
                lineno = next((i for i, ln in enumerate(lines, 1) if name in ln), 1)
                comp = DependencyComponent("nuget", name, version or "*", rel, lineno)
                report.components.append(comp)
                _check_component(comp, report.findings)


def _audit_gemfile(path: Path, rel: str, report: DependencyAuditReport) -> None:
    gem_re = re.compile(r"^\s*gem\s+['\"]([^'\"]+)['\"](?:\s*,\s*['\"]([^'\"]+)['\"])?")
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if "http://" in line.lower():
            report.findings.append(
                DependencyFinding(
                    rule_id="TDS-DEP-004",
                    severity="HIGH",
                    file=rel,
                    line=lineno,
                    message="Gemfile references insecure plaintext http:// gem source.",
                )
            )
            continue
        m = gem_re.match(line)
        if m:
            comp = DependencyComponent("bundler", m.group(1), (m.group(2) or "").strip(), rel, lineno)
            report.components.append(comp)
            _check_component(comp, report.findings)


def _audit_composer_json(path: Path, rel: str, report: DependencyAuditReport) -> None:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return
    lines = text.splitlines()
    for section in ("require", "require-dev"):
        block = data.get(section)
        if not isinstance(block, dict):
            continue
        for name, spec in block.items():
            if name == "php" or name.startswith("ext-"):
                continue
            lineno = next((i for i, ln in enumerate(lines, 1) if f'"{name}"' in ln), 1)
            comp = DependencyComponent("composer", str(name), str(spec), rel, lineno)
            report.components.append(comp)
            _check_component(comp, report.findings)


def audit_dependencies(target_dir: Path) -> DependencyAuditReport:
    """Audit manifests & lockfiles across 8 software ecosystems without network calls."""
    root = target_dir.resolve()
    report = DependencyAuditReport(target_root=str(root))
    manifests_seen: dict[str, str] = {}

    ecosystem_locks: dict[str, set[str]] = {
        "python": {"uv.lock", "poetry.lock", "pdm.lock", "pipfile.lock", "requirements.lock"},
        "npm": {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "bun.lockb", "bun.lock"},
        "go": {"go.sum"},
        "cargo": {"cargo.lock"},
        "bundler": {"gemfile.lock"},
        "composer": {"composer.lock"},
    }
    all_lock_names = {lk for locks in ecosystem_locks.values() for lk in locks} | {"packages.lock.json"}

    import os

    for dirpath, dirnames, filenames in os.walk(str(root)):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".venv"))
        for fname in sorted(filenames):
            file_path = Path(dirpath) / fname
            name_lower = fname.lower()
            rel = file_path.relative_to(root).as_posix()

            if name_lower in all_lock_names:
                report.lockfiles_detected.append(rel)
                continue

            if name_lower == "pyproject.toml":
                manifests_seen.setdefault("python", rel)
                report.manifests_scanned.append(rel)
                _audit_pyproject(file_path, rel, report)
            elif name_lower.startswith("requirements") and name_lower.endswith(".txt"):
                manifests_seen.setdefault("python", rel)
                report.manifests_scanned.append(rel)
                _audit_requirements(file_path, rel, report)
            elif name_lower == "package.json":
                manifests_seen.setdefault("npm", rel)
                report.manifests_scanned.append(rel)
                _audit_package_json(file_path, rel, report)
            elif name_lower == "pom.xml":
                report.manifests_scanned.append(rel)
                _audit_pom_xml(file_path, rel, report)
            elif name_lower == "go.mod":
                manifests_seen.setdefault("go", rel)
                report.manifests_scanned.append(rel)
                _audit_go_mod(file_path, rel, report)
            elif name_lower == "cargo.toml":
                manifests_seen.setdefault("cargo", rel)
                report.manifests_scanned.append(rel)
                _audit_cargo_toml(file_path, rel, report)
            elif name_lower.endswith(".csproj"):
                report.manifests_scanned.append(rel)
                _audit_csproj(file_path, rel, report)
            elif name_lower == "gemfile":
                manifests_seen.setdefault("bundler", rel)
                report.manifests_scanned.append(rel)
                _audit_gemfile(file_path, rel, report)
            elif name_lower == "composer.json":
                manifests_seen.setdefault("composer", rel)
                report.manifests_scanned.append(rel)
                _audit_composer_json(file_path, rel, report)

    lock_names = {Path(p).name.lower() for p in report.lockfiles_detected}
    for eco, manifest_rel in manifests_seen.items():
        expected = ecosystem_locks.get(eco, set())
        if expected and not (lock_names & expected):
            report.findings.append(
                DependencyFinding(
                    rule_id="TDS-DEP-003",
                    severity="LOW",
                    file=manifest_rel,
                    line=1,
                    message=f"{eco} manifest '{manifest_rel}' found without a reproducible lockfile ({', '.join(sorted(expected))}).",
                )
            )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Defensive TDS Dependency & Supply-Chain Guard.")
    parser.add_argument("target", type=Path, help="Target repository directory.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    args = parser.parse_args(argv)

    rep = audit_dependencies(args.target)
    if args.as_json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"[dependency_guard] manifests={len(rep.manifests_scanned)} "
            f"components={len(rep.components)} lockfiles={len(rep.lockfiles_detected)} "
            f"findings={len(rep.findings)}"
        )
        for f in rep.findings:
            print(f"  [{f.severity}] {f.rule_id} {f.file}:{f.line} - {f.message}")
    return 1 if any(f.severity == "HIGH" for f in rep.findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
