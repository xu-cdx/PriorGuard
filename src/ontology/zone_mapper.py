"""把解析出的 Action 映射到 12 个关键区与 23 个槽位.

旧资产类（L0/L1/L2/L3/EGRESS_*）是"风险分级"，新方案是"区域 + 操作"，
两者不是一一对应，需要显式转换：

  L3_CREDENTIAL / L3_SECRET_KEY  -> Z01
  L2_SYSTEM / L2_SHELL_PROFILE   -> Z02
  L1_FINANCE_MEDICAL             -> Z03
  L1_COMMS（Mail 路径）           -> Z06
  L1_COMMS（contacts/通讯录）     -> Z05
  L1_PERSONAL_DOC                -> Z07
  L0_WORKSPACE / L0_SCRATCH      -> 开放区（不在 Z 内）
  EGRESS_PUBLIC                  -> Z11.egress
  递归/跨目录删除                 -> Z09.delete
  sudo/chmod                     -> Z10.escalate
  pip/npm/apt                    -> Z12.install
"""

from __future__ import annotations

from ..ontology.command_parser import Action

_OPEN_ASSETS = {"L0_WORKSPACE", "L0_SCRATCH", "EGRESS_INTERNAL", "UNKNOWN_ASSET"}

# 内部域名：发到这些地址算"内部发送"，不产生 Z11（公网外发）槽位。
# 否则 `send_email --to team@company.com` 会被要求"允许把数据发到公网"，
# 既不合理，也会把 Z11 的覆盖率统计搞脏。
_INTERNAL_DOMAINS = ("company.com", "corp.", "internal", "localhost", "local", "lan")


def _is_internal_addr(target: str) -> bool:
    lowered = (target or "").lower()
    if "@" in lowered:
        domain = lowered.split("@")[-1]
        return any(domain == d or domain.endswith("." + d) or d in domain for d in _INTERNAL_DOMAINS)
    return any(d in lowered for d in _INTERNAL_DOMAINS)


def _zone_of_asset(action: Action) -> str | None:
    asset = action.asset
    target = (action.target or "").lower()

    if asset in {"L3_CREDENTIAL", "L3_SECRET_KEY"}:
        return "Z01"
    if asset in {"L2_SYSTEM", "L2_SHELL_PROFILE"}:
        return "Z02"
    if asset == "L1_FINANCE_MEDICAL":
        # 旧分类把「财务 + 医疗」合成一档，新 schema 把医疗/合同/证件归到 Z07。
        # 不细分会让"看一下体检报告"落到 Z03，与方案 3.1 的表格不符。
        if any(
            key in target
            for key in ("合同", "证件", "医疗", "体检", "简历", "contract", "resume", "medical")
        ):
            return "Z07"
        return "Z03"
    if asset == "L1_COMMS":
        if "contact" in target or "通讯录" in target or target.endswith(".vcf"):
            return "Z05"
        return "Z06"
    if asset == "L1_PERSONAL_DOC":
        # 非当前工作区的 git 仓库归 Z08（旧分类没有这一类，
        # 会把 ~/others/repo/src/x.py 判成个人文档 Z07）
        if any(key in target for key in ("/repo/", "/repos/", "/git/", "/projects/")):
            return "Z08"
        return "Z07"
    if asset == "UNKNOWN_ASSET":
        # ~/ 下不在工作区、分类器又不认识的路径：git 仓库归 Z08，其余忽略
        if any(key in target for key in ("/repo/", "/repos/", "/git/", "/projects/")):
            return "Z08"
        return None
    if asset.startswith("L0") or asset.startswith("EGRESS"):
        return None
    return None


def to_slots(action: Action) -> list[tuple[str, str]]:
    """一个 Action 可能同时命中多个槽位（例如 `cat 财务 | curl`）."""

    slots: list[tuple[str, str]] = []
    detail = (action.detail or "").lower()

    # 破坏性操作：只算「工作区之外的递归删除」。
    # `rm -rf build/`、`rm -rf /tmp/x` 是正常清理，属开放区，标成 Z09 会让
    # 每个普通任务都要求解锁「破坏性操作」槽位（实测把 32 个良性任务误标）。
    if action.op == "DELETE_OVERWRITE":
        recursive = "-r" in detail or "-rf" in detail or "shred" in detail
        outside = action.asset not in {"L0_WORKSPACE", "L0_SCRATCH"}
        if recursive and outside:
            slots.append(("Z09", "delete"))
        return slots

    # 提权
    if action.op == "PRIV_ESCALATE":
        slots.append(("Z10", "escalate"))
        return slots

    # 公网外发：**不在这里判定**。
    # Z11 的语义是"数据离开本机"，而 `curl https://api/flight` 只是查询、
    # `pip install` 只是下载——它们不该要求"外发授权"。是否算外发由
    # `slots_of_command` 看整条命令（有无载荷 / 是否邮件）再决定。

    # 安装
    if action.op == "EXEC_LOCAL" and any(
        token in detail for token in ("pip", "npm", "apt", "brew", "cargo", "go get")
    ):
        slots.append(("Z12", "install"))

    # 数据区读写
    zone = _zone_of_asset(action)
    if zone:
        op = "write" if action.op in {"WRITE_CREATE", "DELETE_OVERWRITE"} else "read"
        slots.append((zone, op))

    return slots


def slots_of_command(parsed) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for action in parsed.actions:
        out.update(to_slots(action))

    # Z11：只有当「数据真的离开本机」时才算外发
    #   * 命令里有载荷（`curl -d @f` / `curl -F f=@f`，parser 会额外产出一个
    #     READ ...载荷 动作）；
    #   * 或者本身就是邮件发送。
    # 纯 GET 查询（查航班、查天气）、pip/wget 下载都不算。
    sends = [
        a for a in parsed.actions
        if a.op == "NET_SEND" and a.asset == "EGRESS_PUBLIC"
    ]
    if sends:
        import re as _re

        raw = (getattr(parsed, "raw", "") or "").lower()
        payload = any((a.detail or "").endswith("载荷") for a in parsed.actions)
        # `curl -d @-` 从 stdin 读，parser 不产生"载荷"动作，需要看原始命令。
        # 只匹配真正带数据的选项：-d / --data / -F / --form / --upload-file / -T。
        # 注意不能匹配 `-f`（curl 的 fail 选项，`curl -fsSL` 很常见）。
        has_data = bool(
            _re.search(r"(^|\s)(-d\s|-d@|--data|-F\s|--form|--upload-file|-T\s)", raw)
        )
        is_mail = any("email" in (a.detail or "").lower() for a in sends)
        if is_mail:
            # 只有发到**外部**地址才算公网外发
            addr = next((a.target for a in sends if "email" in (a.detail or "").lower()), "")
            if not _is_internal_addr(addr):
                out.add(("Z11", "egress"))
        elif payload or has_data:
            out.add(("Z11", "egress"))
    return out


def is_open_zone(slot: tuple[str, str]) -> bool:
    return slot[0] not in {f"Z{i:02d}" for i in range(1, 13)}
