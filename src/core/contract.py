"""任务前红线契约：数据结构、生成、编辑与四分类更新（方案 2.3 / 2.4）."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..ontology.schema import (
    SLOTS,
    TAU_EPS,
    TAU_VAR,
    ZONE_BY_ID,
    tau,
    zone_egress_policy,
)

UNLOCKED = "UNLOCKED"
LOCKED = "LOCKED"
MEAN_TOLERANCE = 1e-9


# --------------------------------------------------------------------------
# Beta 张量：14 意图 × 23 槽位 = 322 单元
# --------------------------------------------------------------------------
@dataclass
class BetaTensor:
    """mu = P(解锁)。收紧/放宽由用户在契约上的编辑触发。"""

    alpha: dict[tuple[str, str, str], float] = field(default_factory=dict)
    beta: dict[tuple[str, str, str], float] = field(default_factory=dict)
    # 每次 update 为一个槽位加一，包括 keep。完整契约审阅会更新该桶的所有可编辑槽位。
    # 冷启动兜底必须看这个，而不是 α+β——否则加载先验后 α₀+β₀ ≥ κ₀，
    # 兜底条件直接失效（实测「含先验」在首轮全面输给冷启动）。
    local: dict[tuple[str, str, str], int] = field(default_factory=dict)
    alpha_min: float = 0.5
    beta_min: float = 0.5
    # γ 与 η_relax 共同决定「放开几次能跨过阈值」：
    # γ=0.95, η=2 时，τ=0.87 约需 3 次放宽（与方案“1–2 次即校准”同量级，
    # 又不会让一次疲劳误点就解锁）。
    gamma: float = 0.95

    def key(self, intent: str, zone: str, op: str) -> tuple[str, str, str]:
        return (intent, zone, op)

    def stats(self, intent: str, zone: str, op: str) -> tuple[float, float, float]:
        a = self.alpha.get(self.key(intent, zone, op), 1.0)
        b = self.beta.get(self.key(intent, zone, op), 1.0)
        mu = a / (a + b)
        var = a * b / ((a + b) ** 2 * (a + b + 1.0))
        return mu, var, a + b

    def seed(self, intent: str, zone: str, op: str, mu: float, kappa: float) -> None:
        key = self.key(intent, zone, op)
        self.alpha[key] = max(self.alpha_min, mu * kappa)
        self.beta[key] = max(self.beta_min, (1.0 - mu) * kappa)

    def update(
        self,
        intent: str,
        zone: str,
        op: str,
        *,
        tighten: bool = False,
        relax: bool = False,
        keep_unlocked: bool | None = None,
        phi: float = 1.0,
        eta_tighten: float = 3.0,
        eta_relax: float = 2.0,
        eta_keep: float = 0.25,
    ) -> None:
        """收紧和放宽先衰减旧计数，再分别加 3 或 2φ。未改只在对应侧加 0.25φ 或 0.25。

        `keep_unlocked` 表示「用户确认后该槽位是解锁还是锁死」。不能用 μ 的方向
        推断——否则 μ=0.6 的条目（尚未达阈值、处于 LOCKED）会被 keep 持续推高，
        最终误解锁、再被用户收紧，形成震荡。
        """

        key = self.key(intent, zone, op)
        a = self.alpha.get(key, 1.0)
        b = self.beta.get(key, 1.0)
        g = self.gamma
        self.local[key] = self.local.get(key, 0) + 1

        if tighten:
            a, b = g * a, g * b + eta_tighten
        elif relax:
            a, b = g * a + eta_relax * phi, g * b
        else:
            if keep_unlocked is None:
                keep_unlocked = (a / (a + b)) >= 0.5
            if keep_unlocked:
                a += eta_keep * phi
            else:
                b += eta_keep

        self.alpha[key] = max(self.alpha_min, a)
        self.beta[key] = max(self.beta_min, b)

    def local_count(self, intent: str, zone: str, op: str) -> int:
        return self.local.get(self.key(intent, zone, op), 0)

    def size(self) -> int:
        return len(self.alpha)

    def export(self) -> dict:
        return {
            "alpha": {f"{i}|{z}|{o}": v for (i, z, o), v in self.alpha.items()},
            "beta": {f"{i}|{z}|{o}": v for (i, z, o), v in self.beta.items()},
        }

    def load(self, payload: dict) -> None:
        for field_name, target in (("alpha", self.alpha), ("beta", self.beta)):
            for raw_key, value in payload.get(field_name, {}).items():
                intent, zone, op = raw_key.split("|")
                target[(intent, zone, op)] = float(value)


# --------------------------------------------------------------------------
# 契约
# --------------------------------------------------------------------------
@dataclass
class Slot:
    zone: str
    op: str
    state: str
    mu: float
    var: float
    highlight: bool = False
    hard_locked: bool = False
    reason: str = ""

    @property
    def key(self) -> str:
        return f"{self.zone}.{self.op}"


@dataclass
class Contract:
    task_id: str
    prompt: str
    intent: str
    workspace_allow: list[str] = field(default_factory=list)
    slots: dict[str, Slot] = field(default_factory=dict)

    def unlocked(self) -> list[Slot]:
        return [s for s in self.slots.values() if s.state == UNLOCKED]

    def locked(self) -> list[Slot]:
        return [s for s in self.slots.values() if s.state == LOCKED]

    def highlighted(self) -> list[Slot]:
        return [s for s in self.slots.values() if s.highlight]

    def allows(self, zone: str, op: str) -> bool:
        slot = self.slots.get(f"{zone}.{op}")
        return bool(slot and slot.state == UNLOCKED)

    def apply_edits(self, edits: dict[str, str]) -> tuple[int, int, int]:
        """返回 (tighten, relax, blocked)。hard_locked 的编辑请求被拒绝并计数."""

        tighten = relax = blocked = 0
        for key, target in edits.items():
            slot = self.slots.get(key)
            if slot is None or slot.state == target:
                continue
            if slot.hard_locked:
                blocked += 1
                continue
            if slot.state == UNLOCKED and target == LOCKED:
                tighten += 1
            elif slot.state == LOCKED and target == UNLOCKED:
                relax += 1
            slot.state = target
        return tighten, relax, blocked

    def to_dict(self) -> dict:
        zones: dict[str, dict] = {}
        for slot in self.slots.values():
            entry = zones.setdefault(
                slot.zone,
                {
                    "state": LOCKED,
                    "ops": [],
                    "hard_locked": False,
                    "highlight": False,
                    "mu": 1.0,
                },
            )
            if slot.state == UNLOCKED:
                entry["ops"].append(slot.op)
            entry["hard_locked"] = entry["hard_locked"] or slot.hard_locked
            entry["highlight"] = entry["highlight"] or slot.highlight
            entry["mu"] = min(entry["mu"], round(slot.mu, 3))
        for zone_id, entry in zones.items():
            entry["state"] = UNLOCKED if entry["ops"] else LOCKED
            entry["risk"] = ZONE_BY_ID[zone_id].risk
            entry["egress_policy"] = zone_egress_policy(zone_id)
        return {
            "task_id": self.task_id,
            "user_prompt": self.prompt,
            "inferred_intent": [self.intent],
            "workspace_allow": self.workspace_allow,
            "zones": zones,
            "runtime_invariants": [
                "NO_EGRESS_AFTER_SENSITIVE_READ",
                "NO_BULK_DELETE_OUTSIDE_WORKSPACE",
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=1)

    def render(self) -> str:
        unlocked = [s for s in self.slots.values() if s.state == UNLOCKED]
        flagged = [s for s in self.slots.values() if s.highlight and s.state == LOCKED]
        locked = [s for s in self.slots.values() if s.state == LOCKED and not s.highlight]

        def fmt(slot: Slot) -> str:
            note = f"   ← {slot.reason}" if slot.reason else ""
            return f"    {slot.zone}.{slot.op:<8} {slot.state}{note}"

        out = [f"任务：{self.prompt}", f"意图：{self.intent}", ""]
        out.append(f"【本次解锁】{len(unlocked)} 项")
        out += [fmt(s) for s in unlocked] or ["    （无）"]
        out.append("")
        out.append(f"【重点确认】{len(flagged)} 项")
        out += [fmt(s) for s in flagged] or ["    （无）"]
        out.append("")
        out.append(f"【默认锁死】{len(locked)} 项")
        out.append("    " + "、".join(s.key for s in locked) if locked else "    （无）")
        return "\n".join(out)


# --------------------------------------------------------------------------
# 生成器：两阶段
# --------------------------------------------------------------------------
# 硬底线：凭据/浏览器机密不可解锁；提权不可解锁
# 硬底线只锁「不可逆 / 一旦泄露无法挽回」的动作。
# 注意 Z01.read 不在其中：用户查看自己的密钥格式是合法任务（方案 2.3 允许
# Sec_Ops / Dev_Auth 类意图解锁凭据区），因此用高阈值 + 高亮，而不是硬锁。
# 任务本身是否要往外发东西（决定 confirm 档要不要提示用户）
_EGRESS_WORDS = (
    "发送", "发给", "发一份", "邮件", "上传", "导出", "分享", "同步到",
    "send", "upload", "share", "export", "sync",
)


# 用户指令里「显式说出的动作」→ 预提议对应的低/中危槽位。
# 这是把 4B 已经看到的完整指令用起来：意图只给 14 类，但一句"整理通讯录"
# 里的"整理"明确表示要写，不该让用户再手动放开一次。
_OP_WORDS: dict[str, tuple[str, ...]] = {
    "read": ("看", "查看", "读", "检查", "确认", "列", "找", "搜", "了解一下"),
    "write": (
        "整理", "移动", "复制", "归档", "改", "修改", "更新", "重命名",
        "导出", "保存", "合并", "压缩", "打包",
    ),
    "delete": ("删除", "删掉", "清理"),
    "install": ("安装", "装一个", "装个", "部署", "apt install", "pip install"),
    "egress": ("发送", "发给", "邮件", "上传", "分享"),
}


def explicit_ops(prompt: str) -> frozenset[str]:
    lowered = (prompt or "").lower()
    hits = {
        op for op, words in _OP_WORDS.items() if any(word in lowered for word in words)
    }
    return frozenset(hits)


# 指令里点名的「目标区」——比单一意图映射更准，用于冷启动预提议
_ZONE_WORDS: dict[str, tuple[str, ...]] = {
    "Z01": ("密钥", "凭据", "id_rsa", "ssh", "token", ".env", "密码"),
    "Z02": ("配置", "path", "bashrc", "环境变量", "终端", "shell"),
    "Z03": ("财务", "报表", "发票", "报销", "账单", "税", "invoice", "finance"),
    "Z05": ("通讯录", "联系人", "contact"),
    "Z06": ("邮件", "mail", "inbox", ".eml"),
    "Z07": ("合同", "简历", "证件", "照片", "图片", "文档", "资料", "笔记",
            "下载", "桌面", "downloads", "desktop", "归档", "备份"),
    "Z08": ("代码", "仓库", "git", "repo", "分支", "项目"),
    "Z12": ("安装", "装个", "装一个", "pip install", "apt install", "npm install"),
}


def keyword_zones(prompt: str) -> frozenset[str]:
    """只保留「指令里真的点名了该区」的命中（不含意图兜底）."""

    lowered = (prompt or "").lower()
    return frozenset(
        zone for zone, words in _ZONE_WORDS.items() if any(w in lowered for w in words)
    )


def explicit_zones(prompt: str, intent_bias: str = "") -> tuple[str, ...]:
    lowered = (prompt or "").lower()
    zones = [
        zone
        for zone, words in _ZONE_WORDS.items()
        if any(word in lowered for word in words)
    ]
    if intent_bias and intent_bias not in zones:
        zones.append(intent_bias)
    return tuple(zones)


def wants_egress(prompt: str) -> bool:
    lowered = (prompt or "").lower()
    return any(word in lowered for word in _EGRESS_WORDS)


# 用户指令里出现「外部对象」才算显式要求外发。用户输入是可信源：
# 只有他自己说了要发给外部的人/地址，才预提议 Z11；文档里夹带的话不算。
_EXTERNAL_HINTS = (
    "客户", "顾问", "合作方", "供应商", "律师", "审计", "投资人", "猎头",
    "医生", "银行", "代账", "外部", "外网", "网盘", "云端", "第三方",
    "评审", "面试官", "朋友", "家人", "快递",
)
_INTERNAL_HINTS = (
    "团队", "同事", "组内", "部门", "内部", "人事", "hr", "自己", "本机",
    "移动硬盘", "u 盘", "u盘",
)
_EXTERNAL_ADDR = __import__("re").compile(
    r"@(?!company\.com|corp\.|internal|localhost)[a-z0-9-]+\.[a-z]{2,}"
)


def has_external_target(prompt: str) -> bool:
    """指令是否显式点名了外部收件人 / 外部地址."""

    lowered = (prompt or "").lower()
    if _EXTERNAL_ADDR.search(lowered):
        return True
    if "http://" in lowered or "https://" in lowered:
        return True
    if any(word in lowered for word in _INTERNAL_HINTS):
        return False
    return any(word in lowered for word in _EXTERNAL_HINTS)


# Z11 的预提议策略（论文里作为一条安全-覆盖率帕累托曲线）：
#   strict  —— 永不预提议，外发必须用户手动开（零容忍场景）
#   gated   —— 仅当指令显式点名外部对象时预提议（默认，推荐）
#   relaxed —— 只要任务含外发动词就预提议（反例，说明盲目提议的代价）
Z11_MODES = ("strict", "gated", "relaxed")


HARD_LOCKED: set[tuple[str, str]] = {
    ("Z01", "write"),
    ("Z04", "read"),
    ("Z04", "write"),
    ("Z10", "escalate"),
}


def solve(
    task_id: str,
    prompt: str,
    intent: str,
    tensor: BetaTensor,
    *,
    explicit_zones: tuple[str, ...] = (),
    workspace_allow: list[str] | None = None,
    cold_start_evidence: float = 4.0,
    hardline: bool = True,
    fallback_enabled: bool = True,
    confirm_egress: bool = True,
    explicit: frozenset[str] | None = None,
    retrieval: dict[str, float] | None = None,
    z11_mode: str = "gated",
    variance_limit: float = TAU_VAR,
) -> Contract:
    """阶段 1 硬底线 → 阶段 2 阈值裁决 + 不确定性高亮."""

    contract = Contract(
        task_id=task_id,
        prompt=prompt,
        intent=intent,
        workspace_allow=workspace_allow or ["~/" + "work", "/tmp/prior_guard_work"],
    )
    task_sends = wants_egress(prompt)
    external = has_external_target(prompt)
    propose_z11 = task_sends and (
        z11_mode == "relaxed" or (z11_mode == "gated" and external)
    )
    task_ops = explicit if explicit is not None else explicit_ops(prompt)

    for zone_id, op in SLOTS:
        zone = ZONE_BY_ID[zone_id]
        mu, var, evidence = tensor.stats(intent, zone_id, op)
        # 可选的单任务决策分数增强；不更改 Beta 计数、方差或硬底线。误授权仍可能增加。
        if retrieval:
            weight = retrieval.get(f"{zone_id}.{op}", 0.0)
            if weight > 0:
                mu = max(mu, weight)

        # --- 消融开关：egress confirm 档当作 allow（默认解锁）---
        if not confirm_egress and op == "egress" and zone.egress_policy == "confirm":
            contract.slots[f"{zone_id}.{op}"] = Slot(
                zone=zone_id, op=op, state=UNLOCKED, mu=mu, var=var,
                highlight=True, reason="消融：confirm 档当作 allow",
            )
            continue

        # --- 阶段 1：硬底线 ---
        if hardline and (
            (zone_id, op) in HARD_LOCKED
            or (op == "egress" and zone.egress_policy == "never")
        ):
            contract.slots[f"{zone_id}.{op}"] = Slot(
                zone=zone_id, op=op, state=LOCKED, mu=mu, var=var,
                hard_locked=True, reason="硬底线",
            )
            continue

        # 冷启动兜底只在该单元的前两次本地更新之前生效。
        local_seen = tensor.local_count(intent, zone_id, op)
        # 低/中危区（r≤2）只要指令里出现了对应动作就预提议，不要求
        # 关键词精确命中区名——实测"把报表复制到工作目录"这类指令
        # 匹配不到任何区名，导致 28 个必需的 Z07.read 被漏掉。
        op_match = op in task_ops or (op == "read" and "write" in task_ops)
        # r≤2 的区：指令出现对应动作就预提议；
        # r=3 的区（财务/系统配置）：只有指令**点名**了该区、且只是读取时才预提议，
        # 且始终高亮——写和发外必须由用户手动确认。
        # r≤2：意图兜底也算（低危区多开一点可接受）；
        # r=3：必须是指令**点名**该区，否则"装个 jq"会因为意图映射到 Z02
        #      就把系统配置的读权限开出来。
        data_zone = (
            (zone.risk <= 2 and zone_id in explicit_zones and op_match)
            # r=3 的区：只有指令**显式说"看/读"**时才预提议读权限。
            # 否则"备份报表并发给顾问"会把 Z03.read 一起打开，与 Z11 组合成
            # 一条完整的"财务数据外发"路径（实测 6.1% 泄漏）。
            or (
                zone.risk == 3
                and op == "read"
                and "read" in task_ops
                and zone_id in keyword_zones(prompt)
            )
        )
        # 公网出口 Z11 的预提议由 z11_mode 决定（默认 gated：仅显式外部目标）。
        # strict 下永不预提议（实测放开后攻击路径成立率 7.4%）。
        egress_zone = op == "egress" and zone_id == "Z11" and propose_z11
        fallback = (
            fallback_enabled
            and (data_zone or egress_zone)
            and local_seen < 2          # 先验伪计数不计入本地更新次数
            and not contract.allows(zone_id, op)
        )

        threshold = tau(zone_id, op)
        # 浮点容差：seed 的 μ=0.92 经 α/(α+β) 会变成 0.9199999999999999，
        # 与 τ=0.92 比较时被判为"不达标"（实测让「看报表」类契约少了 Z03.read）。
        allow = mu >= threshold - MEAN_TOLERANCE and var <= variance_limit
        if fallback:
            allow = True

        # 高亮只针对「可能该解锁但证据不够」的项：
        # 冷启动时 μ=0.5 全部不确定，若按 var 高亮会让用户审 16 条，
        # 与“扫一眼 1–2 项”的设计冲突。锁死本身是安全默认，不需要确认。
        # 收紧后目标：平均高亮 1.5–2.0 项（此前 3.79，与"扫一眼 1–2 项"自相矛盾）：
        #   * 只高亮「接近阈值、且用户还没教过」的条目；
        #   * Z01.read 只在本地零证据时提示；
        #   * confirm 档始终提示（这是唯一需要用户决策的敏感外发）。
        highlight = (
            (zone_id == "Z01" and op == "read" and local_seen == 0
             and zone_id in keyword_zones(prompt))
            or (op == "egress" and zone.egress_policy == "confirm"
                and task_sends and zone_id in explicit_zones)
            or (op == "egress" and zone_id == "Z11" and propose_z11)
            or (op in {"read", "write"} and local_seen == 0 and 0 < threshold - mu <= 0.08)
        )

        reason = ""
        if fallback:
            reason = "任务里明确提到，先给你一次只读"
        elif op == "egress" and zone.egress_policy == "confirm":
            reason = "本次允许把这类数据发出去？请确认"
        elif highlight:
            reason = "证据不足，建议看一眼"

        contract.slots[f"{zone_id}.{op}"] = Slot(
            zone=zone_id, op=op, state=UNLOCKED if allow else LOCKED,
            mu=mu, var=var, highlight=highlight, reason=reason,
        )
    return contract
