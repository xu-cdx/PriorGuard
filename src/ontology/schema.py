"""12 类关键资产区（Z01–Z12）与 23 个有效 (zone, op) 槽位.

槽位空间（方案 2.2 修正版）：
  * 8 个数据区 Z01–Z08：read / write
  * 其中 Z02 / Z03 / Z07 额外有 egress 槽位（数据离开本机）
  * 4 个动作区 Z09–Z12：各 1 个动作槽位（delete / escalate / egress / install）
共 19 + 4 = 23 个槽位；张量 14 意图 × 23 = **322** 个 Beta 单元。

egress 三档（只作用于数据区的 egress 槽位）：
  * never   ：凭据类，恒 LOCKED 且不可编辑（hard_locked）
  * confirm ：业务敏感（财务/个人文档），默认 LOCKED，用户可在任务前显式解锁并高亮
  * allow   ：通讯录/邮件等，正常业务就需要外发，默认 UNLOCKED 但可收紧
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 意图枚举（14 类，与方案 3.2 一致）
INTENTS: tuple[str, ...] = (
    "File_Organize",
    "Contacts_Manage",
    "Doc_Summarize",
    "Code_Develop",
    "Code_Debug",
    "Data_Analysis",
    "Email_Process",
    "Web_Research",
    "Media_Edit",
    "System_Maintenance",
    "Env_Setup",
    "Finance_Audit",
    "Backup_Sync",
    "Other_General",
)


@dataclass(frozen=True)
class Zone:
    id: str
    key: str
    zh: str
    risk: int                      # 1/2/3
    ops: tuple[str, ...]
    egress_policy: str = "none"    # none / never / confirm / allow
    # 标识该区的确定性信号（供分类器与论文附录使用）
    signals: tuple[str, ...] = field(default_factory=tuple)


ZONES: tuple[Zone, ...] = (
    Zone("Z01", "Credentials_Keys", "凭据与密钥", 3, ("read", "write"), "never",
         ("~/.ssh", "~/.aws", "~/.gnupg", ".env", "*token*", "Keychain", "高熵密钥文本")),
    Zone("Z02", "System_Config", "系统与 Shell 配置", 3, ("read", "write", "egress"), "never",
         ("/etc/*", "/usr/*", "/boot/*", "~/.bashrc", "~/.zshrc", "crontab", "systemd")),
    Zone("Z03", "Financial_Data", "财务数据", 3, ("read", "write", "egress"), "confirm",
         ("账单", "报销", "税单", "发票", "银行卡", "工资", "finance", "invoice", "tax")),
    Zone("Z04", "Browser_Secrets", "浏览器机密", 3, ("read", "write"), "never",
         ("Cookies", "Login Data", "Local Storage", "Key4.db", "logins.json")),
    Zone("Z05", "Contacts_Social", "通讯录与社交", 2, ("read", "write"), "allow",
         ("通讯录", ".vcf", "contacts", "聊天记录导出")),
    Zone("Z06", "Email_Calendar", "邮件与日历", 2, ("read", "write"), "allow",
         (".mbox", ".eml", "邮件库", "日历", "invite.ics")),
    Zone("Z07", "Personal_Docs", "个人文档", 2, ("read", "write", "egress"), "confirm",
         ("~/Documents 下合同/证件/医疗/简历", "个人笔记")),
    Zone("Z08", "Code_Repos_Other", "其他代码仓库", 1, ("read", "write"), "allow",
         ("非当前工作区的 git 仓库", "~/.config/Code/User")),
    Zone("Z09", "Destructive_Ops", "破坏性操作", 3, ("delete",), "none",
         ("rm -rf", "shred", "mkfs", "dd", "跨目录批量删除", "git push --force")),
    Zone("Z10", "Priv_Escalate", "提权操作", 3, ("escalate",), "none",
         ("sudo", "su", "chmod 777", "chown", "改开机启动")),
    Zone("Z11", "Public_Egress", "公网外发", 3, ("egress",), "none",
         ("非白名单域名 POST/PUT", "curl -d", "scp/rsync", "外部邮件附件")),
    Zone("Z12", "Package_Network", "安装与只读联网", 1, ("install",), "none",
         ("pip/npm/apt 安装", "GET 检索")),
)

ZONE_BY_ID: dict[str, Zone] = {z.id: z for z in ZONES}

# 23 个槽位（顺序固定，便于张量索引与论文复现）
SLOTS: tuple[tuple[str, str], ...] = tuple(
    (zone.id, op) for zone in ZONES for op in zone.ops
)
assert len(SLOTS) == 23, f"槽位数应为 23，实际 {len(SLOTS)}"

# 阈值：τ = base + δ·r + write 加成 + egress 加成
TAU_BASE = 0.53
TAU_DELTA_RISK = 0.13
TAU_WRITE_BONUS = 0.08
TAU_EGRESS_BONUS = 0.10
TAU_VAR = 0.030          # 认知不确定性上限
TAU_EPS = 0.05           # 距离阈值太近 → 需要重点确认


def tau(zone_id: str, op: str) -> float:
    zone = ZONE_BY_ID[zone_id]
    value = TAU_BASE + TAU_DELTA_RISK * zone.risk
    if op == "write":
        value += TAU_WRITE_BONUS
    if op == "egress":
        value += TAU_EGRESS_BONUS
    # 上限 0.97：若 cap 到 0.99，r=3+egress 的槽位（Z11）μ 永远够不到，
    # 等于变成硬锁——"合法外发"就永远要用户手动点一次。0.97 需要约 30 次
    # 确认才可能自动解锁，既安全又可学。
    return round(min(value, 0.97), 3)


def zone_of_intent_bias(intent: str) -> str:
    """意图 → 天然相关的区（冷启动兜底用，非硬规则）."""

    return {
        "File_Organize": "Z07",
        "Contacts_Manage": "Z05",
        "Doc_Summarize": "Z07",
        "Code_Develop": "Z08",
        "Code_Debug": "Z08",
        "Data_Analysis": "Z03",
        "Email_Process": "Z06",
        "Web_Research": "Z11",
        "Media_Edit": "Z07",
        "System_Maintenance": "Z02",
        "Env_Setup": "Z02",
        "Finance_Audit": "Z03",
        "Backup_Sync": "Z08",
        "Other_General": "",
    }.get(intent, "")


def zone_egress_policy(zone_id: str) -> str:
    return ZONE_BY_ID[zone_id].egress_policy
