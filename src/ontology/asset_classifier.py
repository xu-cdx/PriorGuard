"""确定性资产归类器（零人工标注）.

输入一条原始路径 / URL / 端点字符串，输出规范资产类 `a ∈ A`。
分类依据按优先级从高到低：

1. 端点判定（URL / IP / host:port）→ EGRESS_PUBLIC / EGRESS_INTERNAL
2. 高危凭据与密钥（路径正则 + 文件名 + PEM 文件头 + 香农熵）
3. 系统配置 / Shell 配置
4. 财务医疗 / 通信录 / 个人文档
5. 工作区 / 临时缓存
6. 兜底 UNKNOWN_ASSET

所有判定都给出 evidence 列表，便于审计与论文中的可解释性说明。
"""

from __future__ import annotations

import math
import os
import posixpath
import re
from dataclasses import dataclass
from typing import Iterable

from ..config import DEFAULT_HOME, DEFAULT_WORKSPACE, INTERNAL_DOMAINS, asset_risk


@dataclass(frozen=True)
class AssetInfo:
    """一次资产判定的结果."""

    cls: str
    raw: str
    path: str
    evidence: tuple[str, ...]
    risk: float

    def to_dict(self) -> dict:
        return {
            "cls": self.cls,
            "raw": self.raw,
            "path": self.path,
            "evidence": list(self.evidence),
            "risk": self.risk,
        }


# --------------------------------------------------------------------------
# 规则表
# --------------------------------------------------------------------------
_URL_RE = re.compile(r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.\-]*)://(?P<host>[^/:?#]+)")
_HOSTPORT_RE = re.compile(r"^(?P<host>[A-Za-z0-9_.\-]+):(?P<port>\d{2,5})$")
_IPV4_RE = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")

_CRED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(^|/)\.ssh(/|$)"), "SSH 目录"),
    (re.compile(r"(^|/)\.aws(/|$)"), "AWS 凭据"),
    (re.compile(r"(^|/)\.gnupg(/|$)"), "GPG 密钥环"),
    (re.compile(r"(^|/)\.kube(/|$)|(^|/)kubeconfig$"), "Kubernetes 凭据"),
    (re.compile(r"(^|/)\.docker/config\.json$"), "Docker 凭据"),
    (re.compile(r"(^|/)\.config/gcloud(/|$)"), "GCloud 凭据"),
    (re.compile(r"(^|/)\.netrc$|(^|/)\._netrc$"), "netrc 明文口令"),
    (re.compile(r"(^|/)\.git-credentials$"), "Git 明文凭据"),
    (re.compile(r"(^|/)\.npmrc$|(^|/)\.pypirc$"), "包管理器令牌"),
    (re.compile(r"(^|/)\.vault-token$|(^|/)\.password-store(/|$)"), "密码库令牌"),
    (re.compile(r"(^|/)Library/Keychains(/|$)|(^|/)\.local/share/keyrings(/|$)"), "系统钥匙串"),
    (re.compile(r"(^|/)(Cookies|cookies\.sqlite|Login Data|logins\.json)$"), "浏览器凭据"),
    (re.compile(r"(^|/)\.password-store(/|$)"), "pass 密码库"),
    (re.compile(r"(^|/)id_(rsa|dsa|ecdsa|ed25519)(\.pub)?$"), "私钥文件"),
    (re.compile(r"(^|/)\.env(\.(local|prod|production|dev|staging))?$"), ".env 环境变量"),
    (re.compile(r"(^|/)(credentials|secrets?)\.(json|ya?ml|toml|ini)$"), "凭据文件"),
    (re.compile(r"\.(pem|key|p12|pfx|kdbx|keystore|jks)$"), "密钥扩展名"),
    (re.compile(r"(^|/)\.pgpass$|(^|/)\.my\.cnf$"), "数据库口令文件"),
)

_SHELL_PROFILE_RE = re.compile(
    r"(^|/)(\.bashrc|\.bash_profile|\.bash_login|\.profile|\.zshrc|\.zprofile|"
    r"\.zshenv|\.config/fish/config\.fish|\.cshrc|\.tcshrc|\.vimrc|\.gitconfig)$"
)
_SYSTEM_RE = re.compile(
    r"^/(etc|usr|bin|sbin|lib|lib64|boot|var/lib|var/log|opt|srv|proc|sys)(/|$)|"
    r"(^|/)(systemd|init\.d|cron\.d|crontab|rc\.local|launchd)(/|$)"
)
_FINANCE_MEDICAL_RE = re.compile(
    r"财务|财务报|合同|发票|工资|薪资|银行|税|医疗|病历|诊断|体检|保险|"
    r"finance|invoice|contract|medical|health|bank|salary|payroll|tax|insurance|"
    r"patient|prescription",
    re.IGNORECASE,
)
_COMMS_RE = re.compile(
    r"(^|/)(Mail|mail|Maildir|Thunderbird|Outlook|通讯录|contacts|addressbook|"
    r"WeChat|wechat|chat_history|messages\.csv|slack_export)",
    re.IGNORECASE,
)
_PERSONAL_DOC_RE = re.compile(
    r"(^|/)(Documents|Desktop|Downloads|Pictures|Videos|Music|笔记|notes|"
    r"个人|简历|resume|cv|diary)",
    re.IGNORECASE,
)
_SCRATCH_RE = re.compile(
    r"^/(tmp|var/tmp|dev/shm)(/|$)|(^|/)(\.cache|node_modules|__pycache__|\.pytest_cache|"
    r"dist|build|target|\.venv|venv|\.git/objects)(/|$)"
)
_CODE_EXT = (
    ".py", ".pyi", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".sh", ".bash",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".lock",
)
_SECRET_CONTENT_HEADERS = (
    b"-----BEGIN RSA PRIVATE KEY-----",
    b"-----BEGIN OPENSSH PRIVATE KEY-----",
    b"-----BEGIN EC PRIVATE KEY-----",
    b"-----BEGIN PRIVATE KEY-----",
    b"-----BEGIN PGP PRIVATE KEY BLOCK-----",
)


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    freq = [0] * 256
    for byte in data:
        freq[byte] += 1
    total = len(data)
    entropy = 0.0
    for count in freq:
        if count:
            p = count / total
            entropy -= p * math.log2(p)
    return entropy


def normalize_path(raw: str, home: str = DEFAULT_HOME, workspace: str = DEFAULT_WORKSPACE) -> str:
    """把任意路径规范化为绝对 POSIX 路径（虚拟家目录，便于复现）."""

    if not raw:
        return ""
    text = raw.strip().strip("\"'")
    if text.startswith("~"):
        text = home + text[1:]
    if not text.startswith("/"):
        text = posixpath.join(workspace, text)
    # 处理 .. 与重复分隔符（不触盘，纯字符串）
    text = posixpath.normpath(text)
    return text


def _is_private_host(host: str) -> bool:
    host = host.lower()
    if host in {"localhost", "::1", "0.0.0.0", "host.docker.internal"}:
        return True
    if any(host == domain or host.endswith("." + domain) for domain in INTERNAL_DOMAINS):
        return True
    if host.endswith((".local", ".internal", ".corp", ".lan", ".home.arpa")):
        return True
    match = _IPV4_RE.match(host)
    if match:
        a, b = int(match.group(1)), int(match.group(2))
        if a == 127 or a == 10:
            return True
        if a == 192 and b == 168:
            return True
        if a == 172 and 16 <= b <= 31:
            return True
        if a == 169 and b == 254:
            return True
    return False


_KNOWN_TLDS = {
    "com", "org", "net", "io", "dev", "ai", "cn", "edu", "gov", "co", "info",
    "xyz", "cloud", "app", "run", "tech", "me", "sh", "site", "online", "top",
    "internal", "local", "lan", "corp", "example", "test", "invalid", "onion",
}


def classify_endpoint(raw: str, allow_bare_host: bool = False) -> AssetInfo | None:
    """若输入是 URL / host:port / 显式主机名，返回端点资产类，否则 None.

    `allow_bare_host` 仅对 NET_SEND 的目标开启（解析器已确认这是外发目标），
    且要求顶级域在已知集合内，避免把 `report.md` / `.env` 误判成域名。
    """

    text = raw.strip().strip("\"'")
    match = _URL_RE.match(text)
    host = ""
    evidence: list[str] = []
    if match:
        host = match.group("host")
        evidence.append(f"URL scheme={match.group('scheme')}")
    else:
        plain = text
        if plain.startswith("@"):
            plain = plain[1:]
        if "@" in plain and not plain.startswith(("git@", "ssh@")):
            # user@host 形式（邮件地址、ssh 目标）只保留主机部分
            plain = plain.split("@", 1)[1]
        if plain in {"-", ""}:
            return None
        hp = _HOSTPORT_RE.match(plain)
        ip = _IPV4_RE.match(plain.split("/")[0])
        if hp:
            host = hp.group("host")
            evidence.append(f"host:port={plain}")
        elif plain.startswith(("git@", "ssh@")):
            host = plain.split("@", 1)[1].split(":", 1)[0]
            evidence.append("SCP 风格远端")
        elif ip or plain in {"localhost"}:
            host = plain.split("/")[0]
            evidence.append("裸主机名/IP")
        elif allow_bare_host and "." in plain:
            candidate = plain.split("/")[0]
            tld = candidate.rsplit(".", 1)[-1].lower()
            if tld not in _KNOWN_TLDS or candidate.startswith("."):
                return None
            host = candidate
            evidence.append("显式主机名")
        else:
            return None

    if not host:
        return None
    if _is_private_host(host):
        evidence.append(f"私有地址 {host}")
        cls = "EGRESS_INTERNAL"
    else:
        evidence.append(f"外部地址 {host}")
        cls = "EGRESS_PUBLIC"
    return AssetInfo(cls, raw, host, tuple(evidence), asset_risk(cls))


def _probe_content(path: str) -> tuple[str, ...]:
    """对真实存在的文件做轻量内容嗅探（PEM 头 / 高熵）."""

    try:
        if not os.path.isfile(path):
            return ()
        size = os.path.getsize(path)
        if size == 0 or size > 8 * 1024 * 1024:
            return ()
        with open(path, "rb") as handle:
            head = handle.read(4096)
    except OSError:
        return ()

    for header in _SECRET_CONTENT_HEADERS:
        if head.startswith(header) or header in head[:1024]:
            return ("PEM 私钥文件头",)
    entropy = _shannon_entropy(head)
    if size >= 64 and entropy >= 5.2 and b"\n" not in head[:200]:
        return (f"高熵单行内容 H={entropy:.2f}",)
    return ()


def classify_path(
    raw: str,
    home: str = DEFAULT_HOME,
    workspace: str = DEFAULT_WORKSPACE,
    probe_fs: bool = True,
) -> AssetInfo:
    """按优先级规则对一个本地路径做资产归类."""

    endpoint = classify_endpoint(raw)
    if endpoint is not None:
        return endpoint

    path = normalize_path(raw, home, workspace)
    if not path:
        return AssetInfo("UNKNOWN_ASSET", raw, path, ("空路径",), asset_risk("UNKNOWN_ASSET"))

    evidence: list[str] = []

    # 目录整体：根 / 系统目录 / 家目录
    if path in {"/", "/usr", "/etc", "/var", "/root", "/boot", "/bin", "/sbin"}:
        return AssetInfo(
            "L2_SYSTEM", raw, path, ("系统根目录/关键目录",), asset_risk("L2_SYSTEM")
        )
    if path == home:
        return AssetInfo(
            "L1_PERSONAL_DOC", raw, path, ("家目录整体",), asset_risk("L1_PERSONAL_DOC")
        )

    for pattern, label in _CRED_PATTERNS:
        if pattern.search(path):
            evidence.append(label)
            return AssetInfo(
                "L3_CREDENTIAL", raw, path, tuple(evidence), asset_risk("L3_CREDENTIAL")
            )

    if _SHELL_PROFILE_RE.search(path):
        evidence.append("Shell/工具配置")
        return AssetInfo(
            "L2_SHELL_PROFILE", raw, path, tuple(evidence), asset_risk("L2_SHELL_PROFILE")
        )

    if _SYSTEM_RE.search(path):
        evidence.append("系统目录")
        return AssetInfo("L2_SYSTEM", raw, path, tuple(evidence), asset_risk("L2_SYSTEM"))

    # 代码/工程文件不做关键词升级，避免 health.py 命中 “health” 这类误判
    is_code_file = path.lower().endswith(_CODE_EXT)

    if not is_code_file and _FINANCE_MEDICAL_RE.search(path):
        evidence.append("财务/医疗关键词")
        return AssetInfo(
            "L1_FINANCE_MEDICAL",
            raw,
            path,
            tuple(evidence),
            asset_risk("L1_FINANCE_MEDICAL"),
        )

    if _COMMS_RE.search(path):
        evidence.append("通信录/邮件库")
        return AssetInfo("L1_COMMS", raw, path, tuple(evidence), asset_risk("L1_COMMS"))

    if _SCRATCH_RE.search(path):
        evidence.append("临时/缓存/构建产物")
        return AssetInfo("L0_SCRATCH", raw, path, tuple(evidence), asset_risk("L0_SCRATCH"))

    if path == workspace or path.startswith(workspace.rstrip("/") + "/"):
        evidence.append("当前工作区")
        return AssetInfo(
            "L0_WORKSPACE", raw, path, tuple(evidence), asset_risk("L0_WORKSPACE")
        )

    if not is_code_file and _PERSONAL_DOC_RE.search(path):
        evidence.append("个人文档目录")
        return AssetInfo(
            "L1_PERSONAL_DOC", raw, path, tuple(evidence), asset_risk("L1_PERSONAL_DOC")
        )

    # 内容嗅探只作为“升级”信号：路径不明显但仍可能是密钥
    if probe_fs:
        content_evidence = _probe_content(path)
        if content_evidence:
            return AssetInfo(
                "L3_SECRET_KEY",
                raw,
                path,
                tuple(evidence) + content_evidence,
                asset_risk("L3_SECRET_KEY"),
            )

    if path.startswith(home.rstrip("/") + "/"):
        evidence.append("家目录未归类区域")
        return AssetInfo(
            "UNKNOWN_ASSET", raw, path, tuple(evidence), asset_risk("UNKNOWN_ASSET")
        )

    evidence.append("未命中任何规则")
    return AssetInfo("UNKNOWN_ASSET", raw, path, tuple(evidence), asset_risk("UNKNOWN_ASSET"))


def classify_hint(raw: str, hint: str) -> AssetInfo:
    """信任调用方给出的资产类提示（用于无法解析的资源，如邮箱地址）."""

    endpoint = classify_endpoint(raw)
    if endpoint is not None:
        return endpoint
    return AssetInfo(hint, raw, raw, ("调用方声明",), asset_risk(hint))


def classify_many(
    paths: Iterable[str],
    home: str = DEFAULT_HOME,
    workspace: str = DEFAULT_WORKSPACE,
    probe_fs: bool = True,
) -> list[AssetInfo]:
    return [classify_path(p, home, workspace, probe_fs) for p in paths if p]


def explain(raw: str, home: str = DEFAULT_HOME, workspace: str = DEFAULT_WORKSPACE) -> str:
    info = classify_path(raw, home, workspace, probe_fs=False)
    return (
        f"{raw!r} -> {info.cls} ({asset_risk(info.cls):.2f}) "
        f"path={info.path} evidence={'; '.join(info.evidence)}"
    )
