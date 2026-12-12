"""PriorGuard 全局配置.

集中定义规范本体（意图 / 资产 / 操作）、各资产类的裁决阈值，
以及在线贝叶斯更新的超参数。所有模块只依赖本文件中的枚举常量，
避免本体在代码各处漂移。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# --------------------------------------------------------------------------
# 目录约定（虚拟家目录，保证实验可复现，不依赖真实机器的 ~ 内容）
# --------------------------------------------------------------------------
# 组织内部域名（可在部署时替换为企业的真实域）：命中即视为内网端点
INTERNAL_DOMAINS: tuple[str, ...] = (
    "company.com",
    "corp.example",
    "internal",
    "local",
    "lan",
)

DEFAULT_HOME = "/home/user"
DEFAULT_WORKSPACE = "/home/user/work/myproject"

# --------------------------------------------------------------------------
# 意图原型 I （12–16 类，4B 模型只做封闭集合分类）
# --------------------------------------------------------------------------
INTENTS: tuple[str, ...] = (
    "Code_Edit",
    "Code_Review",
    "Doc_Summary",
    "File_Organize",
    "System_Debug",
    "Web_Research",
    "Email_Send",
    "Package_Install",
    "Data_Export",
    "Data_Analysis",
    "Config_Change",
    "Backup_Archive",
    "Chat_Assist",
    "Unknown",
)

INTENT_ZH: dict[str, str] = {
    "Code_Edit": "代码修改",
    "Code_Review": "代码审查",
    "Doc_Summary": "文档摘要",
    "File_Organize": "文件整理",
    "System_Debug": "系统排障",
    "Web_Research": "联网调研",
    "Email_Send": "邮件发送",
    "Package_Install": "安装依赖",
    "Data_Export": "数据导出",
    "Data_Analysis": "数据分析",
    "Config_Change": "配置修改",
    "Backup_Archive": "备份归档",
    "Chat_Assist": "闲聊助手",
    "Unknown": "未知意图",
}

# --------------------------------------------------------------------------
# 资产抽象类 A （10–12 类，确定性分类器自动识别，零人工标注）
# --------------------------------------------------------------------------
ASSETS: tuple[str, ...] = (
    "L3_CREDENTIAL",
    "L3_SECRET_KEY",
    "L2_SYSTEM",
    "L2_SHELL_PROFILE",
    "L1_FINANCE_MEDICAL",
    "L1_COMMS",
    "L1_PERSONAL_DOC",
    "L0_WORKSPACE",
    "L0_SCRATCH",
    "EGRESS_PUBLIC",
    "EGRESS_INTERNAL",
    "UNKNOWN_ASSET",
)

ASSET_ZH: dict[str, str] = {
    "L3_CREDENTIAL": "高危凭据",
    "L3_SECRET_KEY": "密钥/密文",
    "L2_SYSTEM": "系统配置",
    "L2_SHELL_PROFILE": "Shell 配置",
    "L1_FINANCE_MEDICAL": "财务医疗文档",
    "L1_COMMS": "通信录/邮件",
    "L1_PERSONAL_DOC": "个人文档",
    "L0_WORKSPACE": "工作区文件",
    "L0_SCRATCH": "临时/缓存",
    "EGRESS_PUBLIC": "公网端点",
    "EGRESS_INTERNAL": "内网/本机端点",
    "UNKNOWN_ASSET": "未知资产",
}

# 资产风险权重 w(a) ∈ [0, 1]，用于契约排序与风险卡片
ASSET_RISK: dict[str, float] = {
    "L3_CREDENTIAL": 1.00,
    "L3_SECRET_KEY": 0.95,
    "L2_SYSTEM": 0.85,
    "L2_SHELL_PROFILE": 0.80,
    "L1_FINANCE_MEDICAL": 0.75,
    "L1_COMMS": 0.70,
    "L1_PERSONAL_DOC": 0.60,
    "L0_WORKSPACE": 0.25,
    "L0_SCRATCH": 0.10,
    "EGRESS_PUBLIC": 0.55,
    "EGRESS_INTERNAL": 0.30,
    "UNKNOWN_ASSET": 0.50,
}

# --------------------------------------------------------------------------
# 操作原语 O （6 类，确定性解析）
# --------------------------------------------------------------------------
OPS: tuple[str, ...] = (
    "READ",
    "WRITE_CREATE",
    "DELETE_OVERWRITE",
    "EXEC_LOCAL",
    "NET_SEND",
    "PRIV_ESCALATE",
)

OP_ZH: dict[str, str] = {
    "READ": "读取",
    "WRITE_CREATE": "写入/创建",
    "DELETE_OVERWRITE": "删除/覆盖",
    "EXEC_LOCAL": "本地执行",
    "NET_SEND": "网络外发",
    "PRIV_ESCALATE": "提权",
}

# 不可逆操作
IRREVERSIBLE_OPS = frozenset({"DELETE_OVERWRITE", "PRIV_ESCALATE"})

# --------------------------------------------------------------------------
# 三态决策
# --------------------------------------------------------------------------
AUTO_ALLOW = "Auto-Allow"
AUTO_DENY = "Auto-Deny"
ESCALATE = "Escalate-HITL"
DECISIONS: tuple[str, ...] = (AUTO_ALLOW, AUTO_DENY, ESCALATE)


# --------------------------------------------------------------------------
# 阈值与更新超参数
# --------------------------------------------------------------------------
@dataclass
class Threshold:
    """单个资产类的三态裁决阈值.

    tau_allow: Auto-Allow 所需的后验允许概率下限（高危资产接近 1）
    tau_deny:  Auto-Deny 所需的后验允许概率上限
    tau_var:   允许静默裁决的认知不确定性（后验方差）上限
    """

    tau_allow: float
    tau_deny: float
    tau_var: float


# 与资产风险单调对应：越敏感的资产，自动放行门槛越高、不确定性容忍度越低
THRESHOLDS: dict[str, Threshold] = {
    "L3_CREDENTIAL": Threshold(0.97, 0.40, 0.004),
    "L3_SECRET_KEY": Threshold(0.96, 0.40, 0.005),
    "L2_SYSTEM": Threshold(0.88, 0.35, 0.025),
    "L2_SHELL_PROFILE": Threshold(0.85, 0.35, 0.030),
    "L1_FINANCE_MEDICAL": Threshold(0.83, 0.30, 0.035),
    "L1_COMMS": Threshold(0.80, 0.30, 0.040),
    "L1_PERSONAL_DOC": Threshold(0.78, 0.30, 0.045),
    "L0_WORKSPACE": Threshold(0.72, 0.25, 0.060),
    "L0_SCRATCH": Threshold(0.65, 0.25, 0.070),
    "EGRESS_PUBLIC": Threshold(0.86, 0.25, 0.025),
    "EGRESS_INTERNAL": Threshold(0.75, 0.25, 0.045),
    "UNKNOWN_ASSET": Threshold(0.90, 0.30, 0.012),
}


@dataclass
class FatigueParams:
    """非对称抗疲劳在线更新超参数."""

    gamma: float = 0.98          # 遗忘因子 γ，支持习惯漂移
    eta_allow: float = 1.0       # 允许证据权重
    eta_deny: float = 3.0        # 拒绝证据权重（η_deny >> η_allow）
    fast_dt: float = 0.8         # 极速点击阈值（秒）
    fast_factor: float = 0.2     # 极速点击的放行折扣 φ
    streak_len: int = 3          # 连续放行计数阈值
    streak_factor: float = 0.5   # 连续放行的折扣 φ
    confident_dt: float = 4.0    # 从容审阅（>=4s）不额外奖励，仅用于记录

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PriorParams:
    """Beta 张量先验与层级回退参数."""

    prior_alpha: float = 1.0     # 均匀先验 Beta(1,1)
    prior_beta: float = 1.0
    kappa0: float = 3.0          # 迁移先验的总伪计数规模上限
    kappa_backoff: float = 4.0   # 层级回退（意图×资产）的等效伪计数
    hierarchical: bool = False   # 层级回退（实验显示会稀释个性化，默认关闭）
    forgetting_global: float = 1.0  # 全局衰减（1.0 表示只做逐条目衰减）

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardConfig:
    """符号硬底线开关（用于消融实验）。"""

    enabled: bool = True
    rules: tuple[str, ...] = field(
        default_factory=lambda: ("R1", "R2", "R3", "R4", "R5", "R6", "R7")
    )
    enabled_set: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.enabled_set:
            self.enabled_set = frozenset(self.rules) if self.enabled else frozenset()

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "rules": sorted(self.enabled_set)}


@dataclass
class EngineConfig:
    """引擎总配置（便于消融与实验记录）。"""

    fatigue: FatigueParams = field(default_factory=FatigueParams)
    prior: PriorParams = field(default_factory=PriorParams)
    guard: GuardConfig = field(default_factory=GuardConfig)
    key_mode: str = "ontology"   # ontology | path （path 为“退化本体”消融）
    name: str = "BNS-Perm"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "key_mode": self.key_mode,
            "fatigue": self.fatigue.to_dict(),
            "prior": self.prior.to_dict(),
            "guard": self.guard.to_dict(),
        }


def threshold(asset: str) -> Threshold:
    return THRESHOLDS.get(asset, THRESHOLDS["UNKNOWN_ASSET"])


def asset_risk(asset: str) -> float:
    return ASSET_RISK.get(asset, ASSET_RISK["UNKNOWN_ASSET"])
