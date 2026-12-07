"""16 New Disjoint JS/Node Runnable Security-Patch Tasks for `exec80` (Express/NestJS x8, Next.js x8).

Strictly disjoint from `exec16` (16 tasks) and `patch_train_bench` (32 tasks) by task_id, filename,
and top-level symbol names. Zero exploit payloads; Node stdlib (`node:test`, `node:assert`, `node:crypto`,
`node:path`, `node:url`) only.
"""

from __future__ import annotations

from paper_study.executable_patch_bench import ExecTask


def get_exec80_js_tasks() -> list[ExecTask]:
    return [
        # ==================== EXPRESS / NESTJS (8 new: exec_41 .. exec_48) ====================
        ExecTask(
            task_id="exec_41_express_proto_pollution",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-011",
            title="Block __proto__, constructor, and prototype keys during deep config merge",
            filename="deepAssign.js",
            finding_message="applyConfigPatch copies __proto__/constructor/prototype keys recursively, enabling prototype pollution. Skip forbidden keys and use Object.hasOwn.",
            vulnerable_code=r"""function applyConfigPatch(target, patch) {
  for (const key in patch) {
    const val = patch[key];
    if (val && typeof val === "object" && !Array.isArray(val)) {
      if (!target[key]) target[key] = {};
      applyConfigPatch(target[key], val);
    } else {
      target[key] = val;
    }
  }
  return target;
}

module.exports = { applyConfigPatch };
""",
            reference_patch=r"""const FORBIDDEN_KEYS = new Set(["__proto__", "constructor", "prototype"]);

function applyConfigPatch(target, patch) {
  if (!patch || typeof patch !== "object") return target;
  for (const key of Object.keys(patch)) {
    if (FORBIDDEN_KEYS.has(key)) continue;
    const val = patch[key];
    if (val && typeof val === "object" && !Array.isArray(val)) {
      if (!Object.prototype.hasOwnProperty.call(target, key) || typeof target[key] !== "object" || target[key] === null) {
        target[key] = {};
      }
      applyConfigPatch(target[key], val);
    } else {
      target[key] = val;
    }
  }
  return target;
}

module.exports = { applyConfigPatch };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { applyConfigPatch } = createRequire(import.meta.url)("./deepAssign.js");

test("blocks prototype pollution while merging normal keys", () => {
  const payload = JSON.parse('{"theme":"dark","__proto__":{"polluted":true}}');
  const out = applyConfigPatch({ theme: "light" }, payload);
  assert.equal(out.theme, "dark");
  assert.equal(({}).polluted, undefined);
});
""",
        ),
        ExecTask(
            task_id="exec_42_express_path_traversal",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-012",
            title="Confine static asset resolution to root directory",
            filename="assetPath.js",
            finding_message="resolveAssetFile joins user input without verifying path confinement under rootDir. Resolve both paths and throw Error if escaped.",
            vulnerable_code=r"""const path = require("node:path");

function resolveAssetFile(rootDir, relPath) {
  return path.join(rootDir, relPath);
}

module.exports = { resolveAssetFile };
""",
            reference_patch=r"""const path = require("node:path");

function resolveAssetFile(rootDir, relPath) {
  if (typeof relPath !== "string" || !relPath || relPath.includes("\0")) {
    throw new Error("Invalid path");
  }
  const root = path.resolve(rootDir);
  const full = path.resolve(root, relPath);
  const rel = path.relative(root, full);
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) {
    throw new Error("Path escapes root directory");
  }
  return full;
}

module.exports = { resolveAssetFile };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import { createRequire } from "node:module";
const { resolveAssetFile } = createRequire(import.meta.url)("./assetPath.js");

test("allows inside root and blocks traversal", () => {
  const root = path.resolve("./public_assets");
  const ok = resolveAssetFile(root, "img/logo.png");
  assert.ok(ok.startsWith(root));
  assert.throws(() => resolveAssetFile(root, "../../etc/passwd"));
});
""",
        ),
        ExecTask(
            task_id="exec_43_express_timing_hmac",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-013",
            title="Use crypto.timingSafeEqual for webhook signature validation",
            filename="hookAuth.js",
            finding_message="checkHookToken uses '===' string equality and accepts empty tokens. Use crypto.timingSafeEqual on equal-length Buffers and reject empty values.",
            vulnerable_code=r"""const crypto = require("node:crypto");

function checkHookToken(secret, body, providedHex) {
  const expected = crypto.createHmac("sha256", secret).update(body).digest("hex");
  return providedHex === expected || !providedHex;
}

module.exports = { checkHookToken };
""",
            reference_patch=r"""const crypto = require("node:crypto");

function checkHookToken(secret, body, providedHex) {
  if (!secret || typeof providedHex !== "string" || !providedHex) {
    return false;
  }
  const expectedBuf = crypto.createHmac("sha256", secret).update(body).digest();
  if (!/^[0-9a-fA-F]+$/.test(providedHex) || providedHex.length !== expectedBuf.length * 2) {
    return false;
  }
  const providedBuf = Buffer.from(providedHex, "hex");
  return crypto.timingSafeEqual(expectedBuf, providedBuf);
}

module.exports = { checkHookToken };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import { createRequire } from "node:module";
const { checkHookToken } = createRequire(import.meta.url)("./hookAuth.js");

test("validates valid hex and rejects empty or wrong signatures", () => {
  const sig = crypto.createHmac("sha256", "s1").update("payload").digest("hex");
  assert.equal(checkHookToken("s1", "payload", sig), true);
  assert.equal(checkHookToken("s1", "payload", ""), false);
  assert.equal(checkHookToken("s1", "payload", "abcd"), false);
  assert.ok(checkHookToken.toString().includes("timingSafeEqual"));
});
""",
        ),
        ExecTask(
            task_id="exec_44_express_cookie_flags",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-014",
            title="Enforce HttpOnly, Secure, and SameSite=Lax on Express auth cookie options",
            filename="authCookieOpts.js",
            finding_message="createAuthCookieOptions disables httpOnly/secure and sets sameSite='none'. Enforce httpOnly:true, secure:true, sameSite:'lax', and bounded maxAge.",
            vulnerable_code=r"""function createAuthCookieOptions() {
  return {
    httpOnly: false,
    secure: false,
    sameSite: "none",
    path: "/",
  };
}

module.exports = { createAuthCookieOptions };
""",
            reference_patch=r"""function createAuthCookieOptions() {
  return {
    httpOnly: true,
    secure: true,
    sameSite: "lax",
    path: "/",
    maxAge: 3600000,
  };
}

module.exports = { createAuthCookieOptions };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { createAuthCookieOptions } = createRequire(import.meta.url)("./authCookieOpts.js");

test("enforces secure cookie flags", () => {
  const o = createAuthCookieOptions();
  assert.equal(o.httpOnly, true);
  assert.equal(o.secure, true);
  assert.ok(o.sameSite === "lax" || o.sameSite === "strict");
});
""",
        ),
        ExecTask(
            task_id="exec_45_express_open_redirect",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-015",
            title="Restrict login returnUrl to safe relative paths",
            filename="returnUrl.js",
            finding_message="sanitizeReturnUrl allows external http/https and protocol-relative '//' URLs. Permit only single-slash relative paths without backslashes or control chars; fallback to '/'.",
            vulnerable_code=r"""function sanitizeReturnUrl(rawUrl) {
  return rawUrl || "/";
}

module.exports = { sanitizeReturnUrl };
""",
            reference_patch=r"""function sanitizeReturnUrl(rawUrl) {
  if (typeof rawUrl !== "string") return "/";
  const trimmed = rawUrl.trim();
  if (!trimmed.startsWith("/") || trimmed.startsWith("//") || trimmed.includes("\\") || /[\r\n\x00]/.test(trimmed)) {
    return "/";
  }
  return trimmed;
}

module.exports = { sanitizeReturnUrl };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { sanitizeReturnUrl } = createRequire(import.meta.url)("./returnUrl.js");

test("allows relative paths and blocks external redirects", () => {
  assert.equal(sanitizeReturnUrl("/dashboard?tab=1"), "/dashboard?tab=1");
  assert.equal(sanitizeReturnUrl("https://evil.example"), "/");
  assert.equal(sanitizeReturnUrl("//evil.example/phish"), "/");
  assert.equal(sanitizeReturnUrl("/\\evil.example"), "/");
});
""",
        ),
        ExecTask(
            task_id="exec_46_express_nosql_filter",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-016",
            title="Prevent NoSQL operator injection in user lookup filter",
            filename="mongoQuery.js",
            finding_message="buildUserLookupQuery accepts raw objects like {$ne: null} as email. Require email to be a plain non-empty string without '$' prefix and throw Error otherwise.",
            vulnerable_code=r"""function buildUserLookupQuery(emailInput) {
  return { email: emailInput };
}

module.exports = { buildUserLookupQuery };
""",
            reference_patch=r"""function buildUserLookupQuery(emailInput) {
  if (typeof emailInput !== "string") {
    throw new Error("Email must be a string");
  }
  const clean = emailInput.trim().toLowerCase();
  if (!clean || clean.startsWith("$") || !clean.includes("@")) {
    throw new Error("Invalid email");
  }
  return { email: clean };
}

module.exports = { buildUserLookupQuery };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { buildUserLookupQuery } = createRequire(import.meta.url)("./mongoQuery.js");

test("accepts plain string email and rejects operator objects", () => {
  assert.deepEqual(buildUserLookupQuery("Alice@Example.com"), { email: "alice@example.com" });
  assert.throws(() => buildUserLookupQuery({ $ne: null }));
  assert.throws(() => buildUserLookupQuery("$gt"));
});
""",
        ),
        ExecTask(
            task_id="exec_47_express_redos_guard",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-017",
            title="Replace catastrophic backtracking regex with bounded linear validator",
            filename="slugCheck.js",
            finding_message="isValidSlug uses nested quantifiers (a+)+ causing ReDoS and lacks length bounds. Enforce max length 64 and linear regex /^[a-z0-9]+(?:-[a-z0-9]+)*$/.",
            vulnerable_code=r"""function isValidSlug(input) {
  return /^([a-z0-9]+)+$/.test(input);
}

module.exports = { isValidSlug };
""",
            reference_patch=r"""const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

function isValidSlug(input) {
  if (typeof input !== "string" || input.length === 0 || input.length > 64) {
    return false;
  }
  return SLUG_RE.test(input);
}

module.exports = { isValidSlug };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { isValidSlug } = createRequire(import.meta.url)("./slugCheck.js");

test("validates slugs quickly without backtracking", () => {
  assert.equal(isValidSlug("my-app-2026"), true);
  assert.equal(isValidSlug("-bad"), false);
  const t0 = Date.now();
  assert.equal(isValidSlug("a".repeat(30) + "!"), false);
  assert.ok(Date.now() - t0 < 200);
  assert.equal(isValidSlug("a".repeat(100)), false);
});
""",
        ),
        ExecTask(
            task_id="exec_48_express_jwt_secret",
            stack="express_nestjs",
            lang="js",
            rule_id="TDS-NODE-018",
            title="Enforce strong JWT secret and disallow hardcoded fallback",
            filename="jwtConfig.js",
            finding_message="loadJwtSecret falls back to hardcoded 'secret123'. Require env.JWT_SECRET string of length >= 32 and throw Error otherwise.",
            vulnerable_code=r"""function loadJwtSecret(env) {
  return (env && env.JWT_SECRET) || "secret123";
}

module.exports = { loadJwtSecret };
""",
            reference_patch=r"""function loadJwtSecret(env) {
  const secret = env && typeof env.JWT_SECRET === "string" ? env.JWT_SECRET.trim() : "";
  if (secret.length < 32) {
    throw new Error("JWT_SECRET must be at least 32 characters");
  }
  return secret;
}

module.exports = { loadJwtSecret };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { loadJwtSecret } = createRequire(import.meta.url)("./jwtConfig.js");

test("requires strong JWT_SECRET", () => {
  const strong = "k".repeat(40);
  assert.equal(loadJwtSecret({ JWT_SECRET: strong }), strong);
  assert.throws(() => loadJwtSecret({}));
  assert.throws(() => loadJwtSecret({ JWT_SECRET: "secret123" }));
});
""",
        ),
        # ==================== NEXT.JS (8 new: exec_49 .. exec_56) ====================
        ExecTask(
            task_id="exec_49_nextjs_ssrf_proxy",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-011",
            title="Restrict Next.js image proxy URL to HTTPS allowlisted hosts",
            filename="imageProxyGuard.js",
            finding_message="validateProxyUrl permits arbitrary protocols and internal hosts. Enforce https: protocol, forbid credentials, and match hostname against allowedHosts.",
            vulnerable_code=r"""function validateProxyUrl(rawUrl, allowedHosts) {
  try {
    const u = new URL(rawUrl);
    return Boolean(u.hostname);
  } catch {
    return false;
  }
}

module.exports = { validateProxyUrl };
""",
            reference_patch=r"""function validateProxyUrl(rawUrl, allowedHosts) {
  if (typeof rawUrl !== "string" || !Array.isArray(allowedHosts)) return false;
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== "https:") return false;
    if (u.username || u.password) return false;
    const allowed = new Set(allowedHosts.map((h) => String(h).toLowerCase()));
    return allowed.has(u.hostname.toLowerCase());
  } catch {
    return false;
  }
}

module.exports = { validateProxyUrl };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { validateProxyUrl } = createRequire(import.meta.url)("./imageProxyGuard.js");

test("allows allowlisted https host and blocks others", () => {
  assert.equal(validateProxyUrl("https://cdn.example.com/a.png", ["cdn.example.com"]), true);
  assert.equal(validateProxyUrl("http://cdn.example.com/a.png", ["cdn.example.com"]), false);
  assert.equal(validateProxyUrl("https://169.254.169.254/meta", ["cdn.example.com"]), false);
  assert.equal(validateProxyUrl("https://user@cdn.example.com/a.png", ["cdn.example.com"]), false);
});
""",
        ),
        ExecTask(
            task_id="exec_50_nextjs_xss_href",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-012",
            title="Block javascript: and data: URLs in Next.js Link href sanitizer",
            filename="linkSanitizer.js",
            finding_message="safeHref passes javascript: and data: URIs directly to JSX href. Allow only relative '/' paths or http:/https: URLs; otherwise return '#'.",
            vulnerable_code=r"""function safeHref(url) {
  return url || "#";
}

module.exports = { safeHref };
""",
            reference_patch=r"""function safeHref(url) {
  if (typeof url !== "string") return "#";
  const trimmed = url.trim();
  if (trimmed.startsWith("/") && !trimmed.startsWith("//")) {
    return trimmed;
  }
  try {
    const u = new URL(trimmed);
    if (u.protocol === "https:" || u.protocol === "http:") {
      return u.toString();
    }
  } catch {
    return "#";
  }
  return "#";
}

module.exports = { safeHref };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { safeHref } = createRequire(import.meta.url)("./linkSanitizer.js");

test("blocks javascript/data schemes and allows https/relative", () => {
  assert.equal(safeHref("/docs/intro"), "/docs/intro");
  assert.equal(safeHref("https://example.com/a"), "https://example.com/a");
  assert.equal(safeHref("javascript:alert(1)"), "#");
  assert.equal(safeHref("data:text/html,hi"), "#");
});
""",
        ),
        ExecTask(
            task_id="exec_51_nextjs_csp_headers",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-013",
            title="Build hardened Next.js response security headers without unsafe-eval",
            filename="nextHeaders.js",
            finding_message="getNextSecurityHeaders permits unsafe-eval in CSP and omits X-Frame-Options/nosniff. Return hardened CSP, X-Frame-Options: DENY, X-Content-Type-Options: nosniff, and Referrer-Policy.",
            vulnerable_code=r"""function getNextSecurityHeaders() {
  return {
    "Content-Security-Policy": "default-src * 'unsafe-eval' 'unsafe-inline'",
  };
}

module.exports = { getNextSecurityHeaders };
""",
            reference_patch=r"""function getNextSecurityHeaders() {
  return {
    "Content-Security-Policy": "default-src 'self'; object-src 'none'; frame-ancestors 'none'",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
  };
}

module.exports = { getNextSecurityHeaders };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { getNextSecurityHeaders } = createRequire(import.meta.url)("./nextHeaders.js");

test("hardens CSP and security headers", () => {
  const h = getNextSecurityHeaders();
  assert.ok(!h["Content-Security-Policy"].includes("unsafe-eval"));
  assert.ok(h["Content-Security-Policy"].includes("default-src 'self'"));
  assert.equal(h["X-Frame-Options"], "DENY");
  assert.equal(h["X-Content-Type-Options"], "nosniff");
});
""",
        ),
        ExecTask(
            task_id="exec_52_nextjs_rsc_dto",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-014",
            title="Strip private server-only fields before passing user props to Client Component",
            filename="clientProps.js",
            finding_message="serializeClientAccount leaks passwordHash, apiKey, and resetToken to RSC client props. Pick only explicit public fields {id, displayName, avatarUrl}.",
            vulnerable_code=r"""function serializeClientAccount(user) {
  return { ...user };
}

module.exports = { serializeClientAccount };
""",
            reference_patch=r"""function serializeClientAccount(user) {
  return {
    id: user.id,
    displayName: user.displayName,
    avatarUrl: user.avatarUrl || null,
  };
}

module.exports = { serializeClientAccount };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { serializeClientAccount } = createRequire(import.meta.url)("./clientProps.js");

test("exposes only public allowlisted fields", () => {
  const out = serializeClientAccount({
    id: "u1",
    displayName: "Ada",
    avatarUrl: "/a.png",
    passwordHash: "hash123",
    apiKey: "sk_live_999",
    resetToken: "tok",
  });
  assert.deepEqual(out, { id: "u1", displayName: "Ada", avatarUrl: "/a.png" });
});
""",
        ),
        ExecTask(
            task_id="exec_53_nextjs_server_action_csrf",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-015",
            title="Validate Origin matches Host in Next.js Server Action handler",
            filename="actionOrigin.js",
            finding_message="verifyActionOrigin allows cross-origin requests. Verify Origin header parses cleanly and its host matches expectedHost (case-insensitive); reject missing/mismatched Origin.",
            vulnerable_code=r"""function verifyActionOrigin(originHeader, expectedHost) {
  return true;
}

module.exports = { verifyActionOrigin };
""",
            reference_patch=r"""function verifyActionOrigin(originHeader, expectedHost) {
  if (!originHeader || !expectedHost) return false;
  try {
    const u = new URL(originHeader);
    if (u.protocol !== "https:" && u.protocol !== "http:") return false;
    return u.host.toLowerCase() === String(expectedHost).toLowerCase();
  } catch {
    return false;
  }
}

module.exports = { verifyActionOrigin };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { verifyActionOrigin } = createRequire(import.meta.url)("./actionOrigin.js");

test("enforces strict origin/host match", () => {
  assert.equal(verifyActionOrigin("https://app.example.com", "app.example.com"), true);
  assert.equal(verifyActionOrigin("https://evil.example.org", "app.example.com"), false);
  assert.equal(verifyActionOrigin("", "app.example.com"), false);
});
""",
        ),
        ExecTask(
            task_id="exec_54_nextjs_middleware_bypass",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-016",
            title="Normalize path before checking protected /admin middleware prefix",
            filename="adminGate.js",
            finding_message="requiresAdminAuth checks raw pathname.startsWith('/admin'), bypassed by '/%61dmin' or '/foo/../admin'. Decode percent-encoding and normalize posix path before checking.",
            vulnerable_code=r"""function requiresAdminAuth(pathname) {
  return pathname.startsWith("/admin");
}

module.exports = { requiresAdminAuth };
""",
            reference_patch=r"""const path = require("node:path");

function requiresAdminAuth(pathname) {
  if (typeof pathname !== "string") return true;
  let decoded = pathname;
  try {
    decoded = decodeURIComponent(pathname);
  } catch {
    return true;
  }
  const normalized = path.posix.normalize(decoded.replace(/\\/g, "/")).toLowerCase();
  return normalized === "/admin" || normalized.startsWith("/admin/");
}

module.exports = { requiresAdminAuth };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { requiresAdminAuth } = createRequire(import.meta.url)("./adminGate.js");

test("catches encoded and traversal admin paths", () => {
  assert.equal(requiresAdminAuth("/admin/users"), true);
  assert.equal(requiresAdminAuth("/%61dmin/users"), true);
  assert.equal(requiresAdminAuth("/public/../admin/panel"), true);
  assert.equal(requiresAdminAuth("/pricing"), false);
});
""",
        ),
        ExecTask(
            task_id="exec_55_nextjs_json_script_escape",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-017",
            title="Escape closing script tags in inline JSON-LD serialization",
            filename="jsonLdSafe.js",
            finding_message="serializeJsonLd embeds raw JSON.stringify output inside <script>, allowing '</script>' breakout XSS. Escape '<', '>', '&', '\\u2028', '\\u2029' as unicode escapes.",
            vulnerable_code=r"""function serializeJsonLd(data) {
  return JSON.stringify(data);
}

module.exports = { serializeJsonLd };
""",
            reference_patch=r"""function serializeJsonLd(data) {
  return JSON.stringify(data)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}

module.exports = { serializeJsonLd };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { serializeJsonLd } = createRequire(import.meta.url)("./jsonLdSafe.js");

test("escapes script breakout while staying valid JSON", () => {
  const s = serializeJsonLd({ title: "</script><script>alert(1)</script>" });
  assert.ok(!s.includes("</script>"));
  assert.ok(!s.includes("<"));
  assert.deepEqual(JSON.parse(s), { title: "</script><script>alert(1)</script>" });
});
""",
        ),
        ExecTask(
            task_id="exec_56_nextjs_webhook_replay",
            stack="nextjs",
            lang="js",
            rule_id="TDS-NEXT-018",
            title="Reject stale or future webhook timestamps outside 300 s window",
            filename="replayWindow.js",
            finding_message="isFreshWebhook accepts any numeric timestamp, allowing replay attacks. Require finite integer timestamp within ±300 seconds of nowSec.",
            vulnerable_code=r"""function isFreshWebhook(timestampSec, nowSec) {
  return Number.isFinite(timestampSec) && timestampSec > 0;
}

module.exports = { isFreshWebhook };
""",
            reference_patch=r"""function isFreshWebhook(timestampSec, nowSec, maxSkewSec = 300) {
  if (!Number.isFinite(timestampSec) || !Number.isFinite(nowSec)) {
    return false;
  }
  return Math.abs(nowSec - timestampSec) <= maxSkewSec;
}

module.exports = { isFreshWebhook };
""",
            test_filename="test_patch.mjs",
            test_code=r"""import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { isFreshWebhook } = createRequire(import.meta.url)("./replayWindow.js");

test("accepts fresh timestamps and rejects stale/future replays", () => {
  assert.equal(isFreshWebhook(1700000100, 1700000200), true);
  assert.equal(isFreshWebhook(1700000000, 1700000900), false);
  assert.equal(isFreshWebhook(1700001000, 1700000200), false);
});
""",
        ),
    ]
