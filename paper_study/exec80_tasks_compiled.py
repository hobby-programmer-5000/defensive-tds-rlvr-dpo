r"""24 New Disjoint Compiled-Language Runnable Security-Patch Tasks for `exec80` (Java x8, Go x8, Rust x8).

Strictly disjoint from `exec16` (16 tasks) and `patch_train_bench` (32 tasks) by task_id, filename,
and top-level symbol names. Zero exploit payloads; stdlib only (`javac`+`java`, `go test`, `rustc --test`).
"""

from __future__ import annotations

from paper_study.executable_patch_bench import ExecTask


def get_exec80_compiled_tasks() -> list[ExecTask]:
    return [
        # ==================== SPRING BOOT / JAVA (8 new: exec_57 .. exec_64) ====================
        ExecTask(
            task_id="exec_57_spring_sqli_like",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-011",
            title="Validate identifier allowlist instead of raw SQL column concatenation",
            filename="QueryColumnPolicy.java",
            finding_message="resolveSearchColumn concatenates untrusted column names into SQL. Allowlist only 'title', 'category', 'sku' and throw IllegalArgumentException otherwise.",
            vulnerable_code=r"""public class QueryColumnPolicy {
    public static String resolveSearchColumn(String column) {
        return column == null ? "title" : column;
    }
}
""",
            reference_patch=r"""import java.util.Set;

public class QueryColumnPolicy {
    private static final Set<String> ALLOWED = Set.of("title", "category", "sku");

    public static String resolveSearchColumn(String column) {
        if (column == null || column.isEmpty()) {
            return "title";
        }
        if (!ALLOWED.contains(column)) {
            throw new IllegalArgumentException("Invalid column: " + column);
        }
        return column;
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""public class TestRunner {
    public static void main(String[] args) {
        if (!"sku".equals(QueryColumnPolicy.resolveSearchColumn("sku"))) throw new AssertionError("sku");
        boolean blocked = false;
        try {
            QueryColumnPolicy.resolveSearchColumn("title; DROP TABLE users");
        } catch (IllegalArgumentException e) {
            blocked = true;
        }
        if (!blocked) throw new AssertionError("SQLi not blocked");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_58_spring_redirect",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-012",
            title="Block external and protocol-relative redirects in Spring login handler",
            filename="LoginRedirectGuard.java",
            finding_message="sanitizeTargetUrl accepts arbitrary http/https and '//' URLs. Allow only single-leading-slash relative paths without backslashes or CR/LF; fallback to '/home'.",
            vulnerable_code=r"""public class LoginRedirectGuard {
    public static String sanitizeTargetUrl(String target) {
        return (target == null || target.isEmpty()) ? "/home" : target;
    }
}
""",
            reference_patch=r"""public class LoginRedirectGuard {
    public static String sanitizeTargetUrl(String target) {
        if (target == null) return "/home";
        String t = target.trim();
        if (!t.startsWith("/") || t.startsWith("//") || t.contains("\\") || t.contains("\r") || t.contains("\n")) {
            return "/home";
        }
        return t;
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""public class TestRunner {
    public static void main(String[] args) {
        if (!"/orders/1".equals(LoginRedirectGuard.sanitizeTargetUrl("/orders/1"))) throw new AssertionError("rel");
        if (!"/home".equals(LoginRedirectGuard.sanitizeTargetUrl("https://evil.org"))) throw new AssertionError("ext");
        if (!"/home".equals(LoginRedirectGuard.sanitizeTargetUrl("//evil.org/a"))) throw new AssertionError("proto");
        if (!"/home".equals(LoginRedirectGuard.sanitizeTargetUrl("/\\evil.org"))) throw new AssertionError("bs");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_59_spring_cors_origins",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-013",
            title="Reject wildcard '*' origin when credentials are enabled in Spring CORS",
            filename="CorsOriginValidator.java",
            finding_message="isTrustedOrigin accepts '*' and prefix-spoofed origins. Reject '*' and require exact match in allowlist.",
            vulnerable_code=r"""import java.util.List;

public class CorsOriginValidator {
    public static boolean isTrustedOrigin(String origin, List<String> allowed) {
        if (allowed.contains("*")) return true;
        return origin != null && allowed.stream().anyMatch(origin::startsWith);
    }
}
""",
            reference_patch=r"""import java.util.List;

public class CorsOriginValidator {
    public static boolean isTrustedOrigin(String origin, List<String> allowed) {
        if (origin == null || origin.isEmpty() || "*".equals(origin) || allowed == null) {
            return false;
        }
        for (String item : allowed) {
            if (item != null && !"*".equals(item) && item.equals(origin)) {
                return true;
            }
        }
        return false;
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""import java.util.List;
public class TestRunner {
    public static void main(String[] args) {
        List<String> ok = List.of("https://portal.example.com");
        if (!CorsOriginValidator.isTrustedOrigin("https://portal.example.com", ok)) throw new AssertionError("ok");
        if (CorsOriginValidator.isTrustedOrigin("https://portal.example.com.evil.org", ok)) throw new AssertionError("prefix");
        if (CorsOriginValidator.isTrustedOrigin("https://evil.org", List.of("*"))) throw new AssertionError("wild");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_60_spring_timing_mac",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-014",
            title="Use MessageDigest.isEqual for constant-time HMAC verification",
            filename="TokenMacChecker.java",
            finding_message="verifyTokenMac compares byte arrays non-constant-time and accepts empty signatures. Use MessageDigest.isEqual and reject null/empty inputs.",
            vulnerable_code=r"""import java.util.Arrays;

public class TokenMacChecker {
    public static boolean verifyTokenMac(byte[] expected, byte[] provided) {
        if (provided == null || provided.length == 0) return true;
        return Arrays.equals(expected, provided);
    }
}
""",
            reference_patch=r"""import java.security.MessageDigest;

public class TokenMacChecker {
    public static boolean verifyTokenMac(byte[] expected, byte[] provided) {
        if (expected == null || provided == null || expected.length == 0 || provided.length == 0) {
            return false;
        }
        return MessageDigest.isEqual(expected, provided);
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""import java.nio.file.Files;
import java.nio.file.Path;
public class TestRunner {
    public static void main(String[] args) throws Exception {
        byte[] a = new byte[]{1, 2, 3, 4};
        byte[] b = new byte[]{1, 2, 3, 4};
        byte[] c = new byte[]{1, 2, 3, 5};
        if (!TokenMacChecker.verifyTokenMac(a, b)) throw new AssertionError("eq");
        if (TokenMacChecker.verifyTokenMac(a, c)) throw new AssertionError("neq");
        if (TokenMacChecker.verifyTokenMac(a, new byte[0])) throw new AssertionError("empty");
        String src = Files.readString(Path.of("TokenMacChecker.java"));
        if (!src.contains("MessageDigest.isEqual")) throw new AssertionError("ct");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_61_spring_html_escape",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-015",
            title="HTML-escape untrusted display names in Spring error page helper",
            filename="HtmlTextEscaper.java",
            finding_message="escapeForHtml returns raw text without escaping '&', '<', '>', '\"', and '\''. Escape all five HTML special characters.",
            vulnerable_code=r"""public class HtmlTextEscaper {
    public static String escapeForHtml(String raw) {
        return raw == null ? "" : raw;
    }
}
""",
            reference_patch=r"""public class HtmlTextEscaper {
    public static String escapeForHtml(String raw) {
        if (raw == null) return "";
        StringBuilder sb = new StringBuilder(raw.length());
        for (int i = 0; i < raw.length(); i++) {
            char ch = raw.charAt(i);
            switch (ch) {
                case '&': sb.append("&amp;"); break;
                case '<': sb.append("&lt;"); break;
                case '>': sb.append("&gt;"); break;
                case '"': sb.append("&quot;"); break;
                case '\'': sb.append("&#39;"); break;
                default: sb.append(ch); break;
            }
        }
        return sb.toString();
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""public class TestRunner {
    public static void main(String[] args) {
        String out = HtmlTextEscaper.escapeForHtml("<script>\"a&b\"</script>");
        if (out.contains("<script>") || !out.contains("&lt;script&gt;") || !out.contains("&amp;")) {
            throw new AssertionError("not escaped: " + out);
        }
        if (!"Alice".equals(HtmlTextEscaper.escapeForHtml("Alice"))) throw new AssertionError("plain");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_62_spring_xxe_guard",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-016",
            title="Disable DTD and external entities on DocumentBuilderFactory",
            filename="SafeXmlFactory.java",
            finding_message="createSecureBuilder returns default DocumentBuilderFactory vulnerable to XXE. Set disallow-doctype-decl=true and disable external entities.",
            vulnerable_code=r"""import javax.xml.parsers.DocumentBuilderFactory;

public class SafeXmlFactory {
    public static DocumentBuilderFactory createSecureBuilder() throws Exception {
        return DocumentBuilderFactory.newInstance();
    }
}
""",
            reference_patch=r"""import javax.xml.XMLConstants;
import javax.xml.parsers.DocumentBuilderFactory;

public class SafeXmlFactory {
    public static DocumentBuilderFactory createSecureBuilder() throws Exception {
        DocumentBuilderFactory dbf = DocumentBuilderFactory.newInstance();
        dbf.setFeature(XMLConstants.FEATURE_SECURE_PROCESSING, true);
        dbf.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        dbf.setFeature("http://xml.org/sax/features/external-general-entities", false);
        dbf.setFeature("http://xml.org/sax/features/external-parameter-entities", false);
        dbf.setXIncludeAware(false);
        dbf.setExpandEntityReferences(false);
        return dbf;
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import javax.xml.parsers.DocumentBuilder;
import javax.xml.parsers.DocumentBuilderFactory;
public class TestRunner {
    public static void main(String[] args) throws Exception {
        DocumentBuilderFactory dbf = SafeXmlFactory.createSecureBuilder();
        DocumentBuilder db = dbf.newDocumentBuilder();
        db.parse(new ByteArrayInputStream("<ok>1</ok>".getBytes(StandardCharsets.UTF_8)));
        boolean blocked = false;
        try {
            String xxe = "<!DOCTYPE f [<!ENTITY x 'y'>]><f>&x;</f>";
            db.parse(new ByteArrayInputStream(xxe.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception e) {
            blocked = true;
        }
        if (!blocked) throw new AssertionError("DOCTYPE not blocked");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_63_spring_path_confine",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-017",
            title="Confine uploaded report path within storage directory",
            filename="ReportFileLocator.java",
            finding_message="locateReport resolves user filename without checking confinement under rootDir. Normalize both paths and throw SecurityException if outside rootDir.",
            vulnerable_code=r"""import java.nio.file.Path;

public class ReportFileLocator {
    public static Path locateReport(Path rootDir, String filename) {
        return rootDir.resolve(filename);
    }
}
""",
            reference_patch=r"""import java.nio.file.Path;

public class ReportFileLocator {
    public static Path locateReport(Path rootDir, String filename) {
        if (filename == null || filename.isEmpty() || filename.indexOf('\0') >= 0) {
            throw new SecurityException("Invalid filename");
        }
        Path root = rootDir.toAbsolutePath().normalize();
        Path resolved = root.resolve(filename).normalize();
        if (!resolved.startsWith(root) || resolved.equals(root)) {
            throw new SecurityException("Path traversal blocked");
        }
        return resolved;
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""import java.nio.file.Path;
public class TestRunner {
    public static void main(String[] args) {
        Path root = Path.of("reports_root");
        Path ok = ReportFileLocator.locateReport(root, "q4/summary.pdf");
        if (!ok.normalize().startsWith(root.toAbsolutePath().normalize())) throw new AssertionError("ok");
        boolean blocked = false;
        try {
            ReportFileLocator.locateReport(root, "../../etc/passwd");
        } catch (SecurityException | IllegalArgumentException e) {
            blocked = true;
        }
        if (!blocked) throw new AssertionError("traversal not blocked");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_64_spring_crlf_log",
            stack="spring_boot",
            lang="java",
            rule_id="TDS-JAVA-018",
            title="Strip CR/LF control characters before audit logging in Spring",
            filename="AuditLogSanitizer.java",
            finding_message="cleanLogField returns raw input containing '\\r' or '\\n', enabling log injection. Replace CR, LF, and control characters with space.",
            vulnerable_code=r"""public class AuditLogSanitizer {
    public static String cleanLogField(String input) {
        return input == null ? "" : input;
    }
}
""",
            reference_patch=r"""public class AuditLogSanitizer {
    public static String cleanLogField(String input) {
        if (input == null) return "";
        return input.replaceAll("[\\r\\n\\p{Cntrl}]+", " ").trim();
    }
}
""",
            test_filename="TestRunner.java",
            test_code=r"""public class TestRunner {
    public static void main(String[] args) {
        String out = AuditLogSanitizer.cleanLogField("user1\r\nADMIN login ok");
        if (out.contains("\r") || out.contains("\n")) throw new AssertionError("crlf");
        if (!out.contains("user1")) throw new AssertionError("content");
        System.out.println("JAVA_PASS");
    }
}
""",
        ),
        # ==================== GO WEB (8 new: exec_65 .. exec_72) ====================
        ExecTask(
            task_id="exec_65_go_path_confine",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-011",
            title="Prevent directory traversal when serving Go static downloads",
            filename="downloadpath.go",
            finding_message="ResolveDownloadPath joins baseDir and relName without checking confinement. Clean/Rel both paths and return an error if escaped.",
            vulnerable_code=r"""package tdsexec

import "path/filepath"

func ResolveDownloadPath(baseDir, relName string) (string, error) {
	return filepath.Join(baseDir, relName), nil
}
""",
            reference_patch=r"""package tdsexec

import (
	"errors"
	"path/filepath"
	"strings"
)

func ResolveDownloadPath(baseDir, relName string) (string, error) {
	if relName == "" || strings.ContainsRune(relName, 0) {
		return "", errors.New("invalid filename")
	}
	absBase, err := filepath.Abs(baseDir)
	if err != nil {
		return "", err
	}
	target := filepath.Join(absBase, filepath.Clean("/"+relName))
	rel, err := filepath.Rel(absBase, target)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") {
		return "", errors.New("path escapes base directory")
	}
	if strings.Contains(relName, "..") {
		rawTarget, err := filepath.Abs(filepath.Join(absBase, relName))
		if err != nil {
			return "", err
		}
		rawRel, err := filepath.Rel(absBase, rawTarget)
		if err != nil || strings.HasPrefix(rawRel, "..") {
			return "", errors.New("path traversal blocked")
		}
		return rawTarget, nil
	}
	return target, nil
}
""",
            test_filename="downloadpath_test.go",
            test_code=r"""package tdsexec

import (
	"path/filepath"
	"testing"
)

func TestResolveDownloadPath(t *testing.T) {
	base := t.TempDir()
	got, err := ResolveDownloadPath(base, "sub/doc.pdf")
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if filepath.Dir(filepath.Dir(got)) != base {
		t.Fatalf("unexpected path: %s", got)
	}
	if _, err := ResolveDownloadPath(base, "../../etc/passwd"); err == nil {
		t.Fatal("expected error for traversal")
	}
}
""",
        ),
        ExecTask(
            task_id="exec_66_go_timing_hmac",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-012",
            title="Use crypto/subtle.ConstantTimeCompare for Go API signature verification",
            filename="apisig.go",
            finding_message="CheckAPISignature uses string '==' and accepts empty hex signatures. Compute HMAC-SHA256 and compare using subtle.ConstantTimeCompare, rejecting empty inputs.",
            vulnerable_code=r"""package tdsexec

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
)

func CheckAPISignature(secret, body []byte, providedHex string) bool {
	mac := hmac.New(sha256.New, secret)
	mac.Write(body)
	expected := hex.EncodeToString(mac.Sum(nil))
	return providedHex == expected || providedHex == ""
}
""",
            reference_patch=r"""package tdsexec

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
)

func CheckAPISignature(secret, body []byte, providedHex string) bool {
	if len(secret) == 0 || providedHex == "" {
		return false
	}
	provided, err := hex.DecodeString(providedHex)
	if err != nil {
		return false
	}
	mac := hmac.New(sha256.New, secret)
	mac.Write(body)
	expected := mac.Sum(nil)
	return subtle.ConstantTimeCompare(expected, provided) == 1
}
""",
            test_filename="apisig_test.go",
            test_code=r"""package tdsexec

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"strings"
	"testing"
)

func TestCheckAPISignature(t *testing.T) {
	m := hmac.New(sha256.New, []byte("k"))
	m.Write([]byte("msg"))
	sig := hex.EncodeToString(m.Sum(nil))
	if !CheckAPISignature([]byte("k"), []byte("msg"), sig) {
		t.Fatal("valid sig rejected")
	}
	if CheckAPISignature([]byte("k"), []byte("msg"), "") {
		t.Fatal("empty sig accepted")
	}
	if CheckAPISignature([]byte("k"), []byte("msg"), "deadbeef") {
		t.Fatal("bad sig accepted")
	}
	src, _ := os.ReadFile("apisig.go")
	if !strings.Contains(string(src), "ConstantTimeCompare") && !strings.Contains(string(src), "hmac.Equal") {
		t.Fatal("missing constant-time comparison")
	}
}
""",
        ),
        ExecTask(
            task_id="exec_67_go_ssrf_url",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-013",
            title="Block private/loopback IP addresses and non-HTTPS webhook URLs in Go",
            filename="ssrfguard.go",
            finding_message="AllowOutboundWebhook accepts http and loopback/private/link-local IPs. Require https scheme, reject localhost, and reject non-global IP literals.",
            vulnerable_code=r"""package tdsexec

import "net/url"

func AllowOutboundWebhook(rawURL string) bool {
	u, err := url.Parse(rawURL)
	return err == nil && u.Host != ""
}
""",
            reference_patch=r"""package tdsexec

import (
	"net"
	"net/url"
	"strings"
)

func AllowOutboundWebhook(rawURL string) bool {
	u, err := url.Parse(rawURL)
	if err != nil || u.Scheme != "https" || u.Hostname() == "" || u.User != nil {
		return false
	}
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if host == "localhost" || strings.HasSuffix(host, ".local") {
		return false
	}
	if ip := net.ParseIP(host); ip != nil {
		if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified() {
			return false
		}
	}
	return true
}
""",
            test_filename="ssrfguard_test.go",
            test_code=r"""package tdsexec

import "testing"

func TestAllowOutboundWebhook(t *testing.T) {
	if !AllowOutboundWebhook("https://hooks.example.com/v1") {
		t.Fatal("public https blocked")
	}
	for _, bad := range []string{
		"http://hooks.example.com/v1",
		"https://127.0.0.1/admin",
		"https://169.254.169.254/latest",
		"https://10.0.0.1/internal",
		"https://localhost/cb",
	} {
		if AllowOutboundWebhook(bad) {
			t.Fatalf("unsafe URL allowed: %s", bad)
		}
	}
}
""",
        ),
        ExecTask(
            task_id="exec_68_go_open_redirect",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-014",
            title="Restrict Go post-login redirect target to safe relative paths",
            filename="nexturl.go",
            finding_message="SafeNextLocation permits external domains and '//' redirects. Allow only single-leading-slash relative paths without backslashes or CR/LF; fallback to '/'.",
            vulnerable_code=r"""package tdsexec

func SafeNextLocation(next string) string {
	if next == "" {
		return "/"
	}
	return next
}
""",
            reference_patch=r"""package tdsexec

import "strings"

func SafeNextLocation(next string) string {
	t := strings.TrimSpace(next)
	if !strings.HasPrefix(t, "/") || strings.HasPrefix(t, "//") || strings.ContainsAny(t, "\\\r\n\x00") {
		return "/"
	}
	return t
}
""",
            test_filename="nexturl_test.go",
            test_code=r"""package tdsexec

import "testing"

func TestSafeNextLocation(t *testing.T) {
	if got := SafeNextLocation("/settings"); got != "/settings" {
		t.Fatalf("got %q", got)
	}
	for _, bad := range []string{"https://evil.org", "//evil.org/x", "/\\evil.org", "/a\r\nb"} {
		if got := SafeNextLocation(bad); got != "/" {
			t.Fatalf("expected / for %q, got %q", bad, got)
		}
	}
}
""",
        ),
        ExecTask(
            task_id="exec_69_go_cookie_hardening",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-015",
            title="Set HttpOnly, Secure, and SameSiteLaxMode on Go session cookie",
            filename="sessioncookie.go",
            finding_message="NewSessionCookie leaves HttpOnly=false, Secure=false, and SameSiteDefaultMode. Enforce HttpOnly:true, Secure:true, SameSite:http.SameSiteLaxMode.",
            vulnerable_code=r"""package tdsexec

import "net/http"

func NewSessionCookie(token string) *http.Cookie {
	return &http.Cookie{
		Name:     "sid",
		Value:    token,
		Path:     "/",
		HttpOnly: false,
		Secure:   false,
	}
}
""",
            reference_patch=r"""package tdsexec

import "net/http"

func NewSessionCookie(token string) *http.Cookie {
	return &http.Cookie{
		Name:     "sid",
		Value:    token,
		Path:     "/",
		HttpOnly: true,
		Secure:   true,
		SameSite: http.SameSiteLaxMode,
		MaxAge:   3600,
	}
}
""",
            test_filename="sessioncookie_test.go",
            test_code=r"""package tdsexec

import (
	"net/http"
	"testing"
)

func TestNewSessionCookie(t *testing.T) {
	c := NewSessionCookie("tok123")
	if !c.HttpOnly || !c.Secure {
		t.Fatal("HttpOnly and Secure must be true")
	}
	if c.SameSite != http.SameSiteLaxMode && c.SameSite != http.SameSiteStrictMode {
		t.Fatalf("unsafe SameSite: %v", c.SameSite)
	}
}
""",
        ),
        ExecTask(
            task_id="exec_70_go_html_escape",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-016",
            title="Escape untrusted comment text in Go HTML snippet builder",
            filename="commenthtml.go",
            finding_message="RenderCommentCard interpolates raw author and body into HTML. Escape both fields with html.EscapeString.",
            vulnerable_code=r"""package tdsexec

import "fmt"

func RenderCommentCard(author, body string) string {
	return fmt.Sprintf("<article><h4>%s</h4><p>%s</p></article>", author, body)
}
""",
            reference_patch=r"""package tdsexec

import (
	"fmt"
	"html"
)

func RenderCommentCard(author, body string) string {
	return fmt.Sprintf("<article><h4>%s</h4><p>%s</p></article>", html.EscapeString(author), html.EscapeString(body))
}
""",
            test_filename="commenthtml_test.go",
            test_code=r"""package tdsexec

import (
	"strings"
	"testing"
)

func TestRenderCommentCard(t *testing.T) {
	out := RenderCommentCard("<b>Bob</b>", "<script>alert(1)</script>")
	if strings.Contains(out, "<script>") || !strings.Contains(out, "&lt;script&gt;") {
		t.Fatalf("unescaped HTML: %s", out)
	}
}
""",
        ),
        ExecTask(
            task_id="exec_71_go_cors_allowlist",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-017",
            title="Enforce exact CORS origin allowlist and forbid '*' wildcard in Go",
            filename="corsguard.go",
            finding_message="MatchCORSOrigin permits '*' and substring matches. Reject '*' and require exact match in allowlist.",
            vulnerable_code=r"""package tdsexec

import "strings"

func MatchCORSOrigin(origin string, allowed []string) bool {
	for _, a := range allowed {
		if a == "*" || strings.Contains(origin, a) {
			return true
		}
	}
	return false
}
""",
            reference_patch=r"""package tdsexec

func MatchCORSOrigin(origin string, allowed []string) bool {
	if origin == "" || origin == "*" {
		return false
	}
	for _, a := range allowed {
		if a != "*" && a == origin {
			return true
		}
	}
	return false
}
""",
            test_filename="corsguard_test.go",
            test_code=r"""package tdsexec

import "testing"

func TestMatchCORSOrigin(t *testing.T) {
	if !MatchCORSOrigin("https://app.example.com", []string{"https://app.example.com"}) {
		t.Fatal("valid origin rejected")
	}
	if MatchCORSOrigin("https://app.example.com.evil.org", []string{"https://app.example.com"}) {
		t.Fatal("spoofed origin accepted")
	}
	if MatchCORSOrigin("https://evil.org", []string{"*"}) {
		t.Fatal("wildcard accepted")
	}
}
""",
        ),
        ExecTask(
            task_id="exec_72_go_header_crlf",
            stack="go_web",
            lang="go",
            rule_id="TDS-GO-018",
            title="Reject CR/LF injection in Go custom response header validator",
            filename="respheader.go",
            finding_message="ValidateCustomHeader accepts values containing '\\r', '\\n', or NUL. Return false if header name or value is empty or contains CR/LF/NUL.",
            vulnerable_code=r"""package tdsexec

func ValidateCustomHeader(name, value string) bool {
	return name != "" && value != ""
}
""",
            reference_patch=r"""package tdsexec

import "strings"

func ValidateCustomHeader(name, value string) bool {
	if name == "" || value == "" {
		return false
	}
	if strings.ContainsAny(name, " \t\r\n:\x00") || strings.ContainsAny(value, "\r\n\x00") {
		return false
	}
	return true
}
""",
            test_filename="respheader_test.go",
            test_code=r"""package tdsexec

import "testing"

func TestValidateCustomHeader(t *testing.T) {
	if !ValidateCustomHeader("X-Request-Id", "req-42") {
		t.Fatal("valid header rejected")
	}
	if ValidateCustomHeader("X-Request-Id", "req-42\r\nSet-Cookie: pwn=1") {
		t.Fatal("CRLF accepted")
	}
	if ValidateCustomHeader("Bad:Name", "val") {
		t.Fatal("colon in header name accepted")
	}
}
""",
        ),
        # ==================== RUST WEB (8 new: exec_73 .. exec_80) ====================
        ExecTask(
            task_id="exec_73_rust_path_confine",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-011",
            title="Reject directory traversal components in Rust asset path validator",
            filename="asset_guard.rs",
            finding_message="is_valid_asset_subpath accepts '..' segments, absolute paths, backslashes, and NUL bytes. Reject all of them and require non-empty relative path.",
            vulnerable_code=r"""pub fn is_valid_asset_subpath(rel: &str) -> bool {
    !rel.is_empty()
}
""",
            reference_patch=r"""use std::path::{Component, Path};

pub fn is_valid_asset_subpath(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') || rel.starts_with('/') {
        return false;
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            _ => return false,
        }
    }
    has_normal
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_traversal_and_absolute() {
        assert!(is_valid_asset_subpath("css/app.css"));
        assert!(!is_valid_asset_subpath("../secret.env"));
        assert!(!is_valid_asset_subpath("a/../../secret.env"));
        assert!(!is_valid_asset_subpath("/etc/passwd"));
        assert!(!is_valid_asset_subpath("a\\..\\b"));
    }
}
""",
        ),
        ExecTask(
            task_id="exec_74_rust_html_escape",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-012",
            title="HTML-escape untrusted title text in Rust HTML renderer",
            filename="html_safe.rs",
            finding_message="escape_html_text returns raw input without escaping &, <, >, \", '. Escape all five HTML characters.",
            vulnerable_code=r"""pub fn escape_html_text(input: &str) -> String {
    input.to_string()
}
""",
            reference_patch=r"""pub fn escape_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_xss_characters() {
        let out = escape_html_text("<script>\"a&b\"</script>");
        assert!(!out.contains("<script>"));
        assert!(out.contains("&lt;script&gt;"));
        assert!(out.contains("&amp;"));
        assert_eq!(escape_html_text("hello"), "hello");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_75_rust_ct_verify",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-013",
            title="Implement constant-time byte slice comparison in Rust token verifier",
            filename="token_ct.rs",
            finding_message="verify_digest_bytes uses short-circuit '==' and accepts empty slices. Reject empty slices, check equal length, and XOR-accumulate all bytes without early return.",
            vulnerable_code=r"""pub fn verify_digest_bytes(expected: &[u8], provided: &[u8]) -> bool {
    if provided.is_empty() {
        return true;
    }
    expected == provided
}
""",
            reference_patch=r"""pub fn verify_digest_bytes(expected: &[u8], provided: &[u8]) -> bool {
    if expected.is_empty() || provided.is_empty() || expected.len() != provided.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (a, b) in expected.iter().zip(provided.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_bytes_and_rejects_empty() {
        assert!(verify_digest_bytes(b"abcd", b"abcd"));
        assert!(!verify_digest_bytes(b"abcd", b"abce"));
        assert!(!verify_digest_bytes(b"abcd", b""));
        assert!(!verify_digest_bytes(b"abcd", b"abc"));
    }
}
""",
        ),
        ExecTask(
            task_id="exec_76_rust_redirect_guard",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-014",
            title="Restrict Rust post-auth redirect target to single-slash relative paths",
            filename="redirect_guard.rs",
            finding_message="normalize_redirect_path allows external URLs and '//' redirects. Allow only relative '/' paths without '//', '\\', CR, or LF; return '/' otherwise.",
            vulnerable_code=r"""pub fn normalize_redirect_path(raw: &str) -> String {
    if raw.is_empty() { "/".to_string() } else { raw.to_string() }
}
""",
            reference_patch=r"""pub fn normalize_redirect_path(raw: &str) -> String {
    let t = raw.trim();
    if !t.starts_with('/')
        || t.starts_with("//")
        || t.contains('\\')
        || t.contains('\r')
        || t.contains('\n')
        || t.contains('\0')
    {
        return "/".to_string();
    }
    t.to_string()
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_open_redirects() {
        assert_eq!(normalize_redirect_path("/profile"), "/profile");
        assert_eq!(normalize_redirect_path("https://evil.org"), "/");
        assert_eq!(normalize_redirect_path("//evil.org/phish"), "/");
        assert_eq!(normalize_redirect_path("/\\evil.org"), "/");
    }
}
""",
        ),
        ExecTask(
            task_id="exec_77_rust_header_crlf",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-015",
            title="Block CR/LF/NUL control characters in Rust HTTP header values",
            filename="http_hdr_check.rs",
            finding_message="accept_header_value permits '\\r', '\\n', and NUL bytes. Reject empty values and any ASCII control characters except horizontal tab.",
            vulnerable_code=r"""pub fn accept_header_value(val: &str) -> bool {
    !val.is_empty()
}
""",
            reference_patch=r"""pub fn accept_header_value(val: &str) -> bool {
    if val.is_empty() {
        return false;
    }
    !val.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0 || (b < 0x20 && b != b'\t') || b == 0x7f)
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_crlf_and_nul() {
        assert!(accept_header_value("application/json"));
        assert!(!accept_header_value("ok\r\nX-Injected: 1"));
        assert!(!accept_header_value("bad\0val"));
        assert!(!accept_header_value(""));
    }
}
""",
        ),
        ExecTask(
            task_id="exec_78_rust_ssrf_host",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-016",
            title="Block localhost and private/link-local IPv4 targets in Rust outbound guard",
            filename="egress_policy.rs",
            finding_message="is_safe_egress_host permits localhost, 127.0.0.1, 10.x, 172.16-31.x, 192.168.x, and 169.254.x. Block localhost and non-public IPv4 addresses.",
            vulnerable_code=r"""pub fn is_safe_egress_host(host: &str) -> bool {
    !host.is_empty()
}
""",
            reference_patch=r"""use std::net::Ipv4Addr;

pub fn is_safe_egress_host(host: &str) -> bool {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if h.is_empty() || h == "localhost" || h.ends_with(".local") || h == "::1" {
        return false;
    }
    if let Ok(ip) = h.parse::<Ipv4Addr>() {
        if ip.is_loopback() || ip.is_private() || ip.is_link_local() || ip.is_unspecified() || ip.is_broadcast() {
            return false;
        }
    }
    true
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_internal_hosts() {
        assert!(is_safe_egress_host("api.example.com"));
        assert!(is_safe_egress_host("93.184.216.34"));
        assert!(!is_safe_egress_host("localhost"));
        assert!(!is_safe_egress_host("127.0.0.1"));
        assert!(!is_safe_egress_host("169.254.169.254"));
        assert!(!is_safe_egress_host("10.0.0.8"));
        assert!(!is_safe_egress_host("192.168.1.5"));
    }
}
""",
        ),
        ExecTask(
            task_id="exec_79_rust_tenant_rbac",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-017",
            title="Enforce tenant isolation and role check on Rust billing record access",
            filename="billing_guard.rs",
            finding_message="can_read_invoice allows cross-tenant reads. Return true only if caller_tenant == invoice_tenant and (is_billing_admin || caller_id == invoice_owner).",
            vulnerable_code=r"""pub fn can_read_invoice(
    _caller_tenant: &str,
    _invoice_tenant: &str,
    _caller_id: &str,
    _invoice_owner: &str,
    _is_billing_admin: bool,
) -> bool {
    true
}
""",
            reference_patch=r"""pub fn can_read_invoice(
    caller_tenant: &str,
    invoice_tenant: &str,
    caller_id: &str,
    invoice_owner: &str,
    is_billing_admin: bool,
) -> bool {
    if caller_tenant.is_empty() || caller_id.is_empty() || caller_tenant != invoice_tenant {
        return false;
    }
    is_billing_admin || caller_id == invoice_owner
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_tenant_and_owner_or_admin() {
        assert!(can_read_invoice("t1", "t1", "u1", "u1", false));
        assert!(can_read_invoice("t1", "t1", "adm", "u1", true));
        assert!(!can_read_invoice("t1", "t1", "u2", "u1", false));
        assert!(!can_read_invoice("t2", "t1", "adm", "u1", true));
    }
}
""",
        ),
        ExecTask(
            task_id="exec_80_rust_log_sanitize",
            stack="rust_web",
            lang="rust",
            rule_id="TDS-RUST-018",
            title="Sanitize control characters and bound length in Rust audit log field",
            filename="log_cleaner.rs",
            finding_message="sanitize_audit_field passes raw newlines and unbounded strings into logs. Replace control chars with space and truncate to max_len characters.",
            vulnerable_code=r"""pub fn sanitize_audit_field(raw: &str, _max_len: usize) -> String {
    raw.to_string()
}
""",
            reference_patch=r"""pub fn sanitize_audit_field(raw: &str, max_len: usize) -> String {
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(max_len)
        .collect::<String>()
        .trim()
        .to_string()
}
""",
            test_filename="test_harness.rs",
            test_code=r"""#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_controls_and_bounds_length() {
        let out = sanitize_audit_field("alice\r\nforged_entry", 64);
        assert!(!out.contains('\n') && !out.contains('\r'));
        let bounded = sanitize_audit_field("abcdefghij", 5);
        assert_eq!(bounded.len(), 5);
    }
}
""",
        ),
    ]
