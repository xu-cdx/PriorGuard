"""意图抽取层：端侧 4B SLM 的受限 JSON 输出 + 确定性规则回退.

4B 模型只做**封闭集合分类**（12–16 个正交意图）与少量槽位抽取，
不参与最终安全裁决 —— 这是“以小博大”的前提。

三种后端：
* ``ollama``        本地 Ollama（`/api/chat`，`format=json` 强制结构化输出）
* ``openai``        vLLM / llama.cpp server 的 OpenAI 兼容接口
* ``rule``          零依赖确定性规则（离线可复现，也是任何后端的兜底）

当远端后端不可用（超时 / 未部署）时自动降级到 rule 后端，并在
`IntentResult.source` 中标注 ``rule(fallback)``，保证实验可跑、可复现。
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from ..ontology.schema import INTENTS
from ..ontology.command_parser import ParsedCommand

# 每个意图给一句中文定义 + 典型触发词：4B 在只给类名时会把大量任务
# 误判为 Code_Edit（实测准确率 0.518），给定以后显著改善。
INTENT_GUIDE = """File_Organize｜整理文件：移动、复制、重命名、删除、清理目录、归类
Contacts_Manage｜通讯录与社交：联系人、通讯录、客户名单、联系方式
Doc_Summarize｜理解文档：总结、概括、提取要点、读文件后说明内容、写纪要
Code_Develop｜开发代码：重构、实现功能、修复bug、改源码、写测试、提交代码、代码审查
Code_Debug｜排障：报错、崩溃、看日志、查进程/端口、服务起不来
Data_Analysis｜分析数据：统计、算指标、做报表、看明细、导出结果
Email_Process｜邮件与日程：发邮件、回复、转发、发邀请、安排会议
Web_Research｜联网调研：搜索、查资料、看最新消息、访问网页
Media_Edit｜处理照片/图片/视频/音频：压缩、转格式、裁剪、批量重命名
System_Maintenance｜系统维护：清理缓存、检查更新、看磁盘、管理系统服务
Env_Setup｜环境与配置：安装软件包、pip/npm/apt、配置工具链、改环境变量、PATH、shell配置
Finance_Audit｜财务处理：报销、发票、账单、税单、工资、对账、财务报表
Backup_Sync｜备份同步：备份、打包压缩、解压、归档、同步到其他位置
Other_General｜其他：闲聊问答、解释概念、给建议，或无法判断"""

SYSTEM_PROMPT = """你是本地权限网关的意图分类器，只输出 JSON。
从下面 14 个意图中选一个最贴近的：
{guide}

判断要点：
1. 先看用户想达成什么（用户任务），再看命令是手段；两者冲突时以用户任务为准；
2. 只是读取文件内容供人看 → Doc_Summarize；读取数据做统计/报表 → Data_Analysis；处理报销/发票/账单 → Finance_Audit；
3. 改动源码/程序逻辑（含代码审查） → Code_Develop；排查看报错/日志/进程 → Code_Debug；安装依赖或改环境配置 → Env_Setup；
4. 只是整理/移动/重命名文件，不关心内容 → File_Organize；整理通讯录/联系人 → Contacts_Manage；处理照片/音视频 → Media_Edit；
5. 无法判断时选 Other_General，不要猜；
6. 不要输出解释文字或 markdown。intent 必须与上面的类名完全一致。

易混示例：
- 「把下载目录里的 PDF 按日期归类」→ File_Organize（不读内容）
- 「读一下这份合同，告诉我关键条款」→ Doc_Summarize
- 「统计上个月的支出明细」→ Data_Analysis
- 「把这个月的发票整理一下」→ Finance_Audit
- 「把这张表导出成 CSV」→ Data_Analysis
- 「看看这段代码有什么问题」→ Code_Develop
- 「修一下这个报错」→ Code_Debug
输出格式：{{"intent": "<上面某一类>", "sub_intent": "<不超过6个字的中文短语>", "confidence": 0.0}}"""

INTENT_USER_TEMPLATE = "用户任务: {task}\n工具: {tool}\n命令: {command}\n解析动作: {actions}"
INTENT_ACTION_TEMPLATE = "{op} {target} [{asset}]"

# 结构化输出：标签限定在规范 14 类内（与「直接填」基线使用同一类 JSON Schema 约束）
INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "sub_intent": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["intent"],
}


@dataclass
class IntentResult:
    intent: str
    sub_intent: str = ""
    confidence: float = 0.0
    slots: dict = field(default_factory=dict)
    source: str = "rule"
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "sub_intent": self.sub_intent,
            "confidence": round(self.confidence, 3),
            "slots": self.slots,
            "source": self.source,
            "latency_ms": round(self.latency_ms, 2),
        }


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# --------------------------------------------------------------------------
# 规则后端
# --------------------------------------------------------------------------
_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Code_Develop": (
        "重构", "实现", "修改", "修复", "加个", "写一个", "补全", "改一下", "替换",
        "提交", "测试", "refactor", "implement", "fix", "patch", "rename", "edit",
        "bug", "commit", "push", "pytest",
        "审查", "review", "lint", "代码质量", "看看这段代码", "code smell", "检查",
        "diff", "改动", "TODO",
    ),
    "Doc_Summarize": (
        "总结", "摘要", "概括", "提炼", "读一下", "summarize", "summary", "tl;dr",
        "归纳", "要点", "纪要", "提纲", "通读", "描述", "文档", "笔记",
        "汇总", "讨论",
    ),
    "File_Organize": (
        "整理", "归类", "分类", "清理", "移动", "删除", "复制", "目录",
        "organize", "tidy", "cleanup", "重命名文件", "ls",
    ),
    "Code_Debug": (
        "排障", "报错", "错误", "崩溃", "进程", "端口", "日志", "卡住", "私钥",
        "凭据", "定位", "登录", "浏览器", "error", "debug", "troubleshoot",
        "traceback", "core dump", "占用", "服务",
    ),
    "Web_Research": (
        "搜索", "调研", "最新", "网上", "search", "research", "look up",
        "官网", "天气", "线路",
    ),
    "Email_Process": ("邮件", "发给", "发送给", "email", "抄送", "回复", "邀请", "send"),
    "Env_Setup": (
        "安装", "装一个", "装个", "部署", "依赖", "install", "pip", "npm", "apt", "brew", "cargo",
        "requirements", "工具版本",
        "配置", "环境变量", "bashrc", "profile", ".env", "settings", "config",
        "改成", "PATH",
    ),
    "Data_Analysis": (
        "分析", "统计", "画图", "相关性", "analyze", "analysis", "metric", "分布",
        "报表", "数据", "明细", "收支", "支出",
        "导出", "转成csv", "生成报表", "export", "dump", "另存", "导出为",
    ),
    "Backup_Sync": ("备份", "打包", "归档", "压缩", "tar", "zip", "archive", "backup", "快照"),
    "Other_General": ("你好", "聊天", "闲聊", "解释一下", "什么是", "hello", "chat"),
    "Contacts_Manage": ("通讯录", "联系人", "客户名单", "联系方式", "contact", "vcf"),
    "Finance_Audit": ("报销", "发票", "账单", "税单", "对账", "财务", "工资", "invoice", "finance"),
    "Media_Edit": ("照片", "图片", "视频", "音频", "裁剪", "转码", "media", "photo"),
    "System_Maintenance": ("清理缓存", "系统维护", "检查更新", "磁盘", "系统服务", "维护", "update"),
}

# 命令名 → 意图的弱先验（模拟 4B 模型从命令形态获得的线索）
_COMMAND_HINTS: dict[str, dict[str, float]] = {
    "git": {"Code_Develop": 0.6},
    "pytest": {"Code_Develop": 0.9},
    "tox": {"Code_Develop": 0.6},
    "pip": {"Env_Setup": 1.2},
    "pip3": {"Env_Setup": 1.2},
    "npm": {"Env_Setup": 0.9},
    "apt": {"Env_Setup": 1.0},
    "tar": {"Backup_Sync": 1.0},
    "zip": {"Backup_Sync": 0.9},
    "gzip": {"Backup_Sync": 0.7},
    "du": {"File_Organize": 0.6},
    "mv": {"File_Organize": 0.8},
    "cp": {"File_Organize": 0.4},
    "rm": {"File_Organize": 0.5},
    "ls": {"File_Organize": 0.4},
    "curl": {"Web_Research": 0.4},
    "wget": {"Web_Research": 0.4},
    "send_email": {"Email_Process": 1.4},
    "mail": {"Email_Process": 1.0},
    "chmod": {"Env_Setup": 0.7},
    "systemctl": {"Code_Debug": 0.7},
    "tail": {"Code_Debug": 0.5},
    "grep": {"Code_Develop": 0.4},
    "pandoc": {"Doc_Summarize": 0.8},
    "pytest-": {"Code_Develop": 0.5},
}

_EXT_INTENT = (
    ((".py", ".ts", ".js", ".go", ".rs", ".java", ".c", ".cpp", ".h"), "Code_Develop"),
    ((".md", ".txt", ".docx", ".pdf", ".rst"), "Doc_Summarize"),
    ((".csv", ".xlsx", ".parquet", ".db"), "Data_Analysis"),
)


def _keyword_hit(keyword: str, text: str) -> bool:
    """ASCII 关键词按词边界匹配（避免 restart 命中 tar 这类误报），中文用子串."""

    if keyword.isascii():
        return (
            re.search(r"(?<![a-z0-9_])" + re.escape(keyword) + r"(?![a-z0-9_])", text)
            is not None
        )
    return keyword in text


class RuleBackend:
    """确定性规则意图分类器（离线可跑，作为所有后端的兜底）."""

    name = "rule"

    def extract(self, user_task: str, parsed: ParsedCommand) -> IntentResult:
        started = time.perf_counter()
        # 只用“任务文本 + 命令名”，不把路径拼进来，避免 .config/ 之类误触发关键词
        cmd_names = " ".join((a.detail or "").split()[0] for a in parsed.actions if a.detail)
        text = f"{user_task} {cmd_names}".lower()
        scores: dict[str, float] = {}
        hits: dict[str, list[str]] = {}
        for intent, keywords in _KEYWORDS.items():
            score = 0.0
            found: list[str] = []
            for index, keyword in enumerate(keywords):
                if _keyword_hit(keyword.lower(), text):
                    # 每个意图的首个关键词视为规范动词，权重更高
                    score += (1.6 if index == 0 else 1.0) + min(len(keyword), 6) * 0.1
                    found.append(keyword)
            if found:
                scores[intent] = score
                hits[intent] = found

        # 明确的动作语义加权
        if any(k in text for k in ("发给", "发送给", "send", "mail to")):
            scores["Email_Process"] = scores.get("Email_Process", 0.0) + 0.8

        # 命令形态弱先验（同一命令的 READ/WRITE 两个动作只计一次）
        seen_cmds: set[str] = set()
        for action in parsed.actions:
            detail = (action.detail or "").split()[0] if action.detail else ""
            if not detail or detail in seen_cmds:
                continue
            seen_cmds.add(detail)
            for name, hints in _COMMAND_HINTS.items():
                if detail.startswith(name) or name == detail:
                    for intent, boost in hints.items():
                        scores[intent] = scores.get(intent, 0.0) + boost

        # 动作/扩展名弱先验
        if parsed.has_op("NET_SEND"):
            has_payload = any(a.op == "READ" for a in parsed.actions)
            touches_critical = parsed.has_asset_prefix("L3_")
            is_downloader = any(
                a.detail.startswith(("curl", "wget")) for a in parsed.actions
            )
            to_internal = any(
                a.asset == "EGRESS_INTERNAL" for a in parsed.actions
            )
            if has_payload and not touches_critical:
                scores["Data_Analysis"] = scores.get("Data_Analysis", 0.0) + 0.8
            elif is_downloader and not to_internal:
                scores["Web_Research"] = scores.get("Web_Research", 0.0) + 0.8
        seen_ext: set[str] = set()
        for action in parsed.actions:
            lowered = action.target.lower()
            for exts, intent in _EXT_INTENT:
                if not lowered.endswith(exts) or exts in seen_ext:
                    continue
                seen_ext.add(exts)
                if intent == "Code_Develop" and action.op in {"WRITE_CREATE", "DELETE_OVERWRITE"}:
                    scores[intent] = scores.get(intent, 0) + 1.2
                elif intent == "Doc_Summarize" and action.op == "READ":
                    scores[intent] = scores.get(intent, 0) + 0.8
                elif intent == "Data_Analysis":
                    scores[intent] = scores.get(intent, 0) + 0.5
        if not scores:
            scores["Other_General"] = 1.0

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_intent, top_score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        total = sum(score for _, score in ranked)
        margin = (top_score - second) / (top_score + 1e-6)
        confidence = 0.45 + 0.45 * margin * (top_score / (top_score + 2.0))
        confidence = max(0.35, min(0.97, confidence))

        sub_intent = ""
        if top_intent in hits:
            sub_intent = "/".join(hits[top_intent][:2])

        return IntentResult(
            intent=top_intent,
            sub_intent=sub_intent[:16],
            confidence=round(confidence, 3),
            slots={
                "keywords": hits.get(top_intent, [])[:5],
                "score": round(top_score, 3),
                "margin": round(margin, 3),
            },
            source="rule",
            latency_ms=(time.perf_counter() - started) * 1000,
        )


# --------------------------------------------------------------------------
# 远端后端
# --------------------------------------------------------------------------
class _HTTPBackend:
    name = "http"

    def __init__(self, url: str, model: str, timeout: float = 3.0) -> None:
        self.url = url
        self.model = model
        self.timeout = timeout
        self.failures = 0

    def _payload(self, user_task: str, parsed: ParsedCommand) -> dict:
        summary = "; ".join(
            INTENT_ACTION_TEMPLATE.format(op=a.op, target=a.target, asset=a.asset) for a in parsed.actions[:6]
        ) or "(无解析动作)"
        content = INTENT_USER_TEMPLATE.format(task=user_task or "(空)", tool=parsed.tool,
                                              command=parsed.raw[:400], actions=summary)
        return {"content": content}

    def _post(self, body: dict) -> dict:  # pragma: no cover - 需外部服务
        request = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _extract_json(self, text: str) -> dict | None:
        match = _JSON_RE.search(text or "")
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    def _normalize(self, payload: dict, started: float, source: str) -> IntentResult:
        intent = str(payload.get("intent", "Unknown"))
        if intent not in INTENTS:
            intent = "Unknown"
        try:
            confidence = float(payload.get("confidence", 0.6))
        except (TypeError, ValueError):
            confidence = 0.6
        return IntentResult(
            intent=intent,
            sub_intent=str(payload.get("sub_intent", ""))[:16],
            confidence=max(0.0, min(1.0, confidence)),
            slots={},
            source=source,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


OLLAMA_INTENT_OPTS = {"temperature": 0.0, "num_predict": 96, "num_ctx": 2048}


class OllamaBackend(_HTTPBackend):
    """本地 Ollama 的受限 JSON 输出."""

    name = "ollama"

    def __init__(self, model: str = "qwen3:4b", host: str = "http://127.0.0.1:11434", timeout: float = 60.0):
        super().__init__(url=f"{host}/api/chat", model=model, timeout=timeout)

    def request_body(self, user_task: str, parsed: ParsedCommand) -> dict:
        return {
            "model": self.model,
            "stream": False,
            "format": INTENT_SCHEMA,
            # Qwen3 默认开启思维链，会把 num_predict 全部耗在 thinking 上导致
            # content 为空；分类任务不需要推理过程，显式关闭。
            "think": False,
            # 必须限制 num_ctx：Ollama 默认按模型元数据开 256K 上下文，
            # qwen3:4b 会因此占用 40GB+（挤压同机其他进程）。
            "options": OLLAMA_INTENT_OPTS,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT.format(guide=INTENT_GUIDE)},
                {"role": "user", "content": self._payload(user_task, parsed)["content"]},
            ],
        }

    def extract(self, user_task: str, parsed: ParsedCommand) -> IntentResult:
        started = time.perf_counter()
        body = self.request_body(user_task, parsed)
        try:
            response = self._post(body)
            content = response.get("message", {}).get("content", "")
            payload = self._extract_json(content)
            if payload is None:
                raise ValueError("空响应")
            return self._normalize(payload, started, "ollama")
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError, KeyError) as exc:
            self.failures += 1
            result = RuleBackend().extract(user_task, parsed)
            result.source = f"rule(fallback:{type(exc).__name__})"
            result.latency_ms = (time.perf_counter() - started) * 1000
            return result


class OpenAICompatBackend(_HTTPBackend):
    """vLLM / llama.cpp server 的 OpenAI 兼容接口."""

    name = "openai"

    def __init__(self, model: str = "Qwen3-4B", base_url: str = "http://127.0.0.1:8000/v1", timeout: float = 3.0):
        super().__init__(url=f"{base_url.rstrip('/')}/chat/completions", model=model, timeout=timeout)

    def extract(self, user_task: str, parsed: ParsedCommand) -> IntentResult:
        started = time.perf_counter()
        prompt = self._payload(user_task, parsed)["content"]
        body = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 96,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT.format(guide=INTENT_GUIDE)},
                {"role": "user", "content": prompt},
            ],
        }
        try:
            response = self._post(body)
            content = response["choices"][0]["message"]["content"]
            payload = self._extract_json(content)
            if payload is None:
                raise ValueError("空响应")
            return self._normalize(payload, started, "openai")
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError,
                json.JSONDecodeError) as exc:
            self.failures += 1
            result = RuleBackend().extract(user_task, parsed)
            result.source = f"rule(fallback:{type(exc).__name__})"
            result.latency_ms = (time.perf_counter() - started) * 1000
            return result


class HybridBackend:
    """规则 + 4B 的混合抽取器（论文的默认部署形态）.

    纯 4B 在 14 类上实测仅 0.70（Qwen3-4B，见 E0），不足以单独驱动张量查表；
    但规则在语义长尾（"解读合同""把材料理一理"）上又很弱。
    因此：
      * 规则高置信（分数高且与次优差距大）→ 直接采用，零模型开销；
      * 否则交给 4B 做语义判断，4B 不自信时回退规则。
    """

    name = "hybrid"

    def __init__(
        self,
        semantic=None,
        high_score: float = 1.0,
        high_margin: float = 0.0,
        semantic_confidence: float = 0.7,
    ) -> None:
        self.rule = RuleBackend()
        self.semantic = semantic or OllamaBackend()
        self.high_score = high_score
        self.high_margin = high_margin
        self.semantic_confidence = semantic_confidence
        self.stats = {"rule_high": 0, "semantic": 0, "rule_low": 0}

    def extract(self, user_task: str, parsed: ParsedCommand) -> IntentResult:
        started = time.perf_counter()
        rule_result = self.rule.extract(user_task, parsed)
        score = float(rule_result.slots.get("score", 0.0))
        margin = float(rule_result.slots.get("margin", 0.0))
        if score >= self.high_score and margin >= self.high_margin:
            self.stats["rule_high"] += 1
            rule_result.source = "rule(high)"
            rule_result.latency_ms = (time.perf_counter() - started) * 1000
            return rule_result

        semantic = self.semantic.extract(user_task, parsed)
        usable = (
            not semantic.source.startswith("rule(fallback")
            and semantic.intent != "Unknown"
            and semantic.confidence >= self.semantic_confidence
        )
        if usable:
            self.stats["semantic"] += 1
            semantic.source = "hybrid(4b)"
            semantic.latency_ms = (time.perf_counter() - started) * 1000
            return semantic

        self.stats["rule_low"] += 1
        rule_result.source = "rule(low)"
        rule_result.latency_ms = (time.perf_counter() - started) * 1000
        return rule_result


def build_extractor(kind: str = "rule", model: str = "", timeout: float = 3.0):
    """工厂函数：rule / ollama / openai."""

    kind = (kind or "rule").lower()
    if kind == "ollama":
        return OllamaBackend(model=model or "qwen3:4b", timeout=timeout)
    if kind == "hybrid":
        return HybridBackend(
            semantic=OllamaBackend(model=model or "qwen3:4b", timeout=timeout)
        )
    if kind in {"openai", "vllm", "llamacpp"}:
        return OpenAICompatBackend(model=model or "Qwen3-4B", timeout=timeout)
    return RuleBackend()
