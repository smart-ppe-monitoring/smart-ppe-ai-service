"""Dynamic Safety Rule Catalog Registry & Effective Rule Config models.

Đồng bộ trực tiếp với smart-ppe-site-service (Phase 2):
- GET /api/v1/safety-rules/internal/catalog -> RuleDefinition
- GET /api/v1/safety-rules/internal/effective -> EffectiveRuleConfig[]
- Tự động dựng bảng alias nhãn lớp AI an toàn (tuyệt đối không ánh xạ alias
  phủ định `no_*` sang lớp dương tính của rule chế độ `ABSENCE`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
from typing import Any, Iterable, Optional

from app.constants import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_CONFIRMATION_DURATION_HELMET_S,
    DEFAULT_CONFIRMATION_DURATION_VEST_S,
    DEFAULT_COOLDOWN_DURATION_S,
    PRESENCE_MODE_ABSENCE,
    PRESENCE_MODE_PRESENCE,
    RULE_CATEGORY_BEHAVIOR,
    RULE_CATEGORY_HAZARD,
    RULE_CATEGORY_PPE,
    RULE_CATEGORY_ZONE,
    SEVERITY_CRITICAL,
    SEVERITY_HIGH,
    SEVERITY_MEDIUM,
    STRATEGY_POLYGON_ROI,
    STRATEGY_PPE_BODY_REGION,
    VIOLATION_NO_BOOTS,
    VIOLATION_NO_GLOVES,
    VIOLATION_NO_GOGGLES,
    VIOLATION_NO_HARNESS,
    VIOLATION_NO_HELMET,
    VIOLATION_NO_VEST,
    VIOLATION_RESTRICTED_AREA,
)
from app.rules.schedule import RuleSchedule

# Các tiền tố phủ định KHÔNG BAO GIỜ được ánh xạ sang lớp dương tính ở chế độ ABSENCE
_NEGATIVE_ALIAS_PREFIXES = ("no_", "no-", "no ", "without_", "without-", "missing_", "missing-")
_HEX_COLOR_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")

# Màu BGR chuẩn của 3 lớp lõi để giữ nguyên thẩm mỹ đã kiểm chứng
_CORE_CLASS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (255, 100, 60),
    "helmet": (80, 200, 0),
    "safety_vest": (0, 170, 255),
}

# Bảng ánh xạ alias cũ của mã vi phạm -> mã chuẩn
LEGACY_RULE_CODE_ALIASES: dict[str, str] = {
    "NO_HARDHAT": VIOLATION_NO_HELMET,
    "NO_HARD_HAT": VIOLATION_NO_HELMET,
    "NO_SAFETY_VEST": VIOLATION_NO_VEST,
    "UNAUTHORIZED_ZONE": VIOLATION_RESTRICTED_AREA,
    "RESTRICT": VIOLATION_RESTRICTED_AREA,
    "NO_GLOVE": VIOLATION_NO_GLOVES,
    "NO_GOGGLE": VIOLATION_NO_GOGGLES,
    "NO_BOOT": VIOLATION_NO_BOOTS,
}


def normalize_rule_code(raw: str) -> str:
    code = str(raw or "").strip().upper()
    return LEGACY_RULE_CODE_ALIASES.get(code, code)


def _norm_label_key(name: str) -> str:
    return str(name or "").strip().lower().replace("-", "").replace("_", "").replace(" ", "")


def _is_negative_alias(raw_alias: str) -> bool:
    s = str(raw_alias or "").strip().lower()
    if any(s.startswith(prefix) for prefix in _NEGATIVE_ALIAS_PREFIXES):
        return True
    compact = _norm_label_key(s)
    return compact.startswith(("nohelmet", "nohardhat", "novest", "nosafetyvest", "noglove", "nogoggle", "noboot", "noharness", "nomask"))


def hex_to_bgr(color_hex: Optional[str], default: tuple[int, int, int] = (200, 200, 255)) -> tuple[int, int, int]:
    if not color_hex:
        return default
    m = _HEX_COLOR_RE.match(str(color_hex).strip())
    if not m:
        return default
    val = m.group(1)
    r = int(val[0:2], 16)
    g = int(val[2:4], 16)
    b = int(val[4:6], 16)
    return (b, g, r)


@dataclass(frozen=True)
class RuleDefinition:
    code: str
    category: str = RULE_CATEGORY_PPE
    display_name_vi: str = ""
    display_name_en: str = ""
    icon: str = "ShieldAlert"
    color_hex: str = "#ef4444"
    default_severity: str = SEVERITY_HIGH
    alert_template_vi: str = "Phát hiện {displayName} tại camera {cameraName} ({zoneName})"
    ai_strategy_type: str = STRATEGY_PPE_BODY_REGION
    ai_rule_metadata: dict[str, Any] = field(default_factory=dict)
    default_params: dict[str, Any] = field(default_factory=dict)
    is_archived: bool = False
    sort_order: int = 0

    @property
    def target_class(self) -> str:
        raw = self.ai_rule_metadata.get("targetClass", self.ai_rule_metadata.get("target_class", ""))
        return str(raw or "").strip().lower()

    @property
    def presence_mode(self) -> str:
        raw = self.ai_rule_metadata.get("presenceMode", self.ai_rule_metadata.get("presence_mode", PRESENCE_MODE_ABSENCE))
        mode = str(raw or PRESENCE_MODE_ABSENCE).strip().upper()
        return PRESENCE_MODE_PRESENCE if mode == PRESENCE_MODE_PRESENCE else PRESENCE_MODE_ABSENCE

    @property
    def body_region(self) -> str:
        raw = self.ai_rule_metadata.get("bodyRegion", self.ai_rule_metadata.get("body_region", "full_body"))
        return str(raw or "full_body").strip().lower()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Optional["RuleDefinition"]:
        if not isinstance(raw, dict):
            return None
        code = normalize_rule_code(str(raw.get("code") or ""))
        if not code:
            return None
        ai_meta = raw.get("aiRuleMetadata", raw.get("ai_rule_metadata"))
        def_params = raw.get("defaultParams", raw.get("default_params"))
        return cls(
            code=code,
            category=str(raw.get("category") or RULE_CATEGORY_PPE).strip().upper(),
            display_name_vi=str(raw.get("displayNameVi", raw.get("display_name_vi", code)) or code),
            display_name_en=str(raw.get("displayNameEn", raw.get("display_name_en", code)) or code),
            icon=str(raw.get("icon") or "ShieldAlert"),
            color_hex=str(raw.get("colorHex", raw.get("color_hex", "#ef4444")) or "#ef4444"),
            default_severity=str(raw.get("defaultSeverity", raw.get("default_severity", SEVERITY_HIGH)) or SEVERITY_HIGH).upper(),
            alert_template_vi=str(raw.get("alertTemplateVi", raw.get("alert_template_vi", "")) or ""),
            ai_strategy_type=str(raw.get("aiStrategyType", raw.get("ai_strategy_type", STRATEGY_PPE_BODY_REGION)) or STRATEGY_PPE_BODY_REGION).strip().upper(),
            ai_rule_metadata=dict(ai_meta) if isinstance(ai_meta, dict) else {},
            default_params=dict(def_params) if isinstance(def_params, dict) else {},
            is_archived=bool(raw.get("isArchived", raw.get("is_archived", False))),
            sort_order=int(raw.get("sortOrder", raw.get("sort_order", 0)) or 0),
        )


@dataclass
class EffectiveRuleConfig:
    code: str
    category: str = RULE_CATEGORY_PPE
    display_name_vi: str = ""
    display_name_en: str = ""
    color_hex: str = "#ef4444"
    ai_strategy_type: str = STRATEGY_PPE_BODY_REGION
    ai_rule_metadata: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    confirmation_seconds: float = 2.0
    cooldown_seconds: float = 30.0
    min_confidence: float = DEFAULT_CONFIDENCE_THRESHOLD
    grace_seconds: Optional[float] = None
    effective_severity: str = SEVERITY_HIGH
    schedules: list[RuleSchedule] = field(default_factory=list)
    extra_params: dict[str, Any] = field(default_factory=dict)
    model_supported: bool = True
    effective_source: str = "CATALOG_DEFAULT"
    is_archived: bool = False
    sort_order: int = 0

    @property
    def target_class(self) -> str:
        raw = self.ai_rule_metadata.get("targetClass", self.ai_rule_metadata.get("target_class", ""))
        return str(raw or "").strip().lower()

    @property
    def presence_mode(self) -> str:
        raw = self.ai_rule_metadata.get("presenceMode", self.ai_rule_metadata.get("presence_mode", PRESENCE_MODE_ABSENCE))
        mode = str(raw or PRESENCE_MODE_ABSENCE).strip().upper()
        return PRESENCE_MODE_PRESENCE if mode == PRESENCE_MODE_PRESENCE else PRESENCE_MODE_ABSENCE

    @property
    def body_region(self) -> str:
        raw = self.ai_rule_metadata.get("bodyRegion", self.ai_rule_metadata.get("body_region", "full_body"))
        return str(raw or "full_body").strip().lower()

    def fingerprint(self) -> tuple[Any, ...]:
        """Dấu vân tay dùng để diff khi hot-reload và chỉ reset streak của rule có thay đổi."""
        sched_sig = tuple(
            (s.days_of_week, s.start_time, s.end_time, s.timezone_name)
            for s in self.schedules
        )
        extra_sig = tuple(sorted((str(k), repr(v)) for k, v in (self.extra_params or {}).items()))
        return (
            bool(self.enabled),
            round(float(self.confirmation_seconds), 3),
            round(float(self.min_confidence), 4),
            sched_sig,
            extra_sig,
            self.ai_strategy_type,
        )

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "category": self.category,
            "display_name_vi": self.display_name_vi,
            "ai_strategy_type": self.ai_strategy_type,
            "enabled": self.enabled,
            "confirmation_seconds": self.confirmation_seconds,
            "cooldown_seconds": self.cooldown_seconds,
            "min_confidence": self.min_confidence,
            "effective_severity": self.effective_severity,
            "model_supported": self.model_supported,
            "effective_source": self.effective_source,
            "schedules": [s.to_dict() for s in self.schedules],
            "extra_params": dict(self.extra_params),
        }


# Bản sao dự phòng cục bộ khớp 100% với DEFAULT_SEED_RULE_CATALOG của smart-ppe-shared-contracts
DEFAULT_BUILTIN_CATALOG: tuple[RuleDefinition, ...] = (
    RuleDefinition(
        code=VIOLATION_NO_HELMET,
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu mũ bảo hộ",
        display_name_en="No Helmet",
        icon="HardHat",
        color_hex="#ef4444",
        default_severity=SEVERITY_HIGH,
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "helmet",
            "aliases": ["hardhat", "hard_hat", "safety_helmet", "no_hardhat"],
            "bodyRegion": "head",
            "presenceMode": PRESENCE_MODE_ABSENCE,
            "xMargin": 0.15,
            "yMin": 0.0,
            "yMax": 0.40,
            "iouMin": 0.0,
        },
        default_params={
            "enabled": True,
            "confirmationSeconds": float(DEFAULT_CONFIRMATION_DURATION_HELMET_S),
            "cooldownSeconds": float(DEFAULT_COOLDOWN_DURATION_S),
            "minConfidence": float(DEFAULT_CONFIDENCE_THRESHOLD),
            "graceSeconds": 1.0,
        },
        sort_order=10,
    ),
    RuleDefinition(
        code=VIOLATION_NO_VEST,
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu áo phản quang",
        display_name_en="No Safety Vest",
        icon="Shirt",
        color_hex="#f59e0b",
        default_severity=SEVERITY_HIGH,
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "safety_vest",
            "aliases": ["vest", "reflective_vest", "no_vest"],
            "bodyRegion": "torso",
            "presenceMode": PRESENCE_MODE_ABSENCE,
            "xMargin": 0.0,
            "yMin": 0.25,
            "yMax": 0.85,
            "iouMin": 0.10,
        },
        default_params={
            "enabled": True,
            "confirmationSeconds": float(DEFAULT_CONFIRMATION_DURATION_VEST_S),
            "cooldownSeconds": float(DEFAULT_COOLDOWN_DURATION_S),
            "minConfidence": float(DEFAULT_CONFIDENCE_THRESHOLD),
            "graceSeconds": 1.0,
        },
        sort_order=20,
    ),
    RuleDefinition(
        code=VIOLATION_RESTRICTED_AREA,
        category=RULE_CATEGORY_ZONE,
        display_name_vi="Xâm nhập vùng cấm",
        display_name_en="Restricted Area Intrusion",
        icon="AlertOctagon",
        color_hex="#dc2626",
        default_severity=SEVERITY_CRITICAL,
        ai_strategy_type=STRATEGY_POLYGON_ROI,
        ai_rule_metadata={
            "targetClass": "person",
            "aliases": ["unauthorized_zone", "restrict"],
            "bodyRegion": "feet",
            "presenceMode": PRESENCE_MODE_PRESENCE,
        },
        default_params={
            "enabled": True,
            "confirmationSeconds": 2.0,
            "cooldownSeconds": float(DEFAULT_COOLDOWN_DURATION_S),
            "minConfidence": 0.65,
            "graceSeconds": 0.5,
        },
        sort_order=30,
    ),
    RuleDefinition(
        code=VIOLATION_NO_GLOVES,
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu găng tay bảo hộ",
        display_name_en="No Safety Gloves",
        icon="Hand",
        color_hex="#8b5cf6",
        default_severity=SEVERITY_MEDIUM,
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "safety_gloves",
            "aliases": ["gloves", "glove", "no_glove", "no_gloves"],
            "bodyRegion": "hands",
            "presenceMode": PRESENCE_MODE_ABSENCE,
            "xMargin": 0.25,
            "yMin": 0.30,
            "yMax": 0.85,
            "iouMin": 0.05,
        },
        default_params={
            "enabled": False,
            "confirmationSeconds": 3.0,
            "cooldownSeconds": 45.0,
            "minConfidence": 0.45,
            "graceSeconds": 0.5,
        },
        sort_order=40,
    ),
    RuleDefinition(
        code=VIOLATION_NO_GOGGLES,
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu kính bảo hộ",
        display_name_en="No Safety Goggles",
        icon="Glasses",
        color_hex="#06b6d4",
        default_severity=SEVERITY_MEDIUM,
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "safety_goggles",
            "aliases": ["goggles", "glasses", "eye_protection", "no_goggles"],
            "bodyRegion": "face",
            "presenceMode": PRESENCE_MODE_ABSENCE,
            "xMargin": 0.15,
            "yMin": 0.05,
            "yMax": 0.30,
            "iouMin": 0.05,
        },
        default_params={
            "enabled": False,
            "confirmationSeconds": 3.0,
            "cooldownSeconds": 45.0,
            "minConfidence": 0.45,
            "graceSeconds": 0.5,
        },
        sort_order=50,
    ),
    RuleDefinition(
        code=VIOLATION_NO_BOOTS,
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu giày bảo hộ",
        display_name_en="No Safety Boots",
        icon="Footprints",
        color_hex="#0ea5e9",
        default_severity=SEVERITY_MEDIUM,
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "safety_boots",
            "aliases": ["boots", "shoes", "safety_shoes", "no_boots"],
            "bodyRegion": "feet",
            "presenceMode": PRESENCE_MODE_ABSENCE,
            "xMargin": 0.15,
            "yMin": 0.70,
            "yMax": 1.05,
            "iouMin": 0.05,
        },
        default_params={
            "enabled": False,
            "confirmationSeconds": 3.0,
            "cooldownSeconds": 45.0,
            "minConfidence": 0.50,
            "graceSeconds": 0.5,
        },
        sort_order=60,
    ),
    RuleDefinition(
        code=VIOLATION_NO_HARNESS,
        category=RULE_CATEGORY_PPE,
        display_name_vi="Thiếu dây đai an toàn",
        display_name_en="No Safety Harness",
        icon="ShieldAlert",
        color_hex="#ec4899",
        default_severity=SEVERITY_CRITICAL,
        ai_strategy_type=STRATEGY_PPE_BODY_REGION,
        ai_rule_metadata={
            "targetClass": "safety_harness",
            "aliases": ["harness", "safety_belt", "no_harness"],
            "bodyRegion": "torso",
            "presenceMode": PRESENCE_MODE_ABSENCE,
            "xMargin": 0.15,
            "yMin": 0.15,
            "yMax": 0.75,
            "iouMin": 0.05,
        },
        default_params={
            "enabled": False,
            "confirmationSeconds": 2.0,
            "cooldownSeconds": 30.0,
            "minConfidence": 0.55,
            "graceSeconds": 0.5,
        },
        sort_order=70,
    ),
)


class RuleCatalogRegistry:
    """Bộ nhớ đệm thread-safe quản lý danh mục quy tắc động cho toàn AI Service."""

    def __init__(self, initial_rules: Optional[Iterable[RuleDefinition]] = None):
        self._lock = threading.RLock()
        self._rules: dict[str, RuleDefinition] = {}
        self._class_to_color: dict[str, tuple[int, int, int]] = dict(_CORE_CLASS_BGR)
        self._loaded_from_remote: bool = False
        self._load_rules_unlocked(initial_rules if initial_rules is not None else DEFAULT_BUILTIN_CATALOG)

    def _load_rules_unlocked(self, rules: Iterable[RuleDefinition]) -> None:
        next_map: dict[str, RuleDefinition] = {}
        next_colors: dict[str, tuple[int, int, int]] = dict(_CORE_CLASS_BGR)
        for item in rules:
            next_map[item.code] = item
            tc = item.target_class
            if tc and tc not in _CORE_CLASS_BGR:
                next_colors[tc] = hex_to_bgr(item.color_hex)
        self._rules = next_map
        self._class_to_color = next_colors

    def reset_to_defaults(self) -> None:
        with self._lock:
            self._load_rules_unlocked(DEFAULT_BUILTIN_CATALOG)
            self._loaded_from_remote = False

    def update_from_api_payload(self, items: list[dict[str, Any]]) -> int:
        parsed: list[RuleDefinition] = []
        for raw in items:
            rule = RuleDefinition.from_dict(raw)
            if rule is not None:
                parsed.append(rule)
        if not parsed:
            return 0
        with self._lock:
            self._load_rules_unlocked(parsed)
            self._loaded_from_remote = True
        return len(parsed)

    @property
    def loaded_from_remote(self) -> bool:
        with self._lock:
            return self._loaded_from_remote

    def get_rule(self, code: str) -> Optional[RuleDefinition]:
        norm = normalize_rule_code(code)
        with self._lock:
            return self._rules.get(norm)

    def get_all_rules(self, include_archived: bool = False) -> list[RuleDefinition]:
        with self._lock:
            rules = list(self._rules.values())
        if not include_archived:
            rules = [r for r in rules if not r.is_archived]
        rules.sort(key=lambda r: (r.sort_order, r.code))
        return rules

    def get_class_color_bgr(self, class_name: str) -> tuple[int, int, int]:
        key = str(class_name or "").strip().lower()
        with self._lock:
            return self._class_to_color.get(key, (220, 220, 220))

    def get_rule_display_name(self, code: str) -> str:
        rule = self.get_rule(code)
        if rule and rule.display_name_vi:
            return rule.display_name_vi
        norm = normalize_rule_code(code)
        if norm == VIOLATION_NO_HELMET:
            return "Không đội mũ bảo hộ lao động"
        if norm == VIOLATION_NO_VEST:
            return "Không mặc áo phản quang"
        if norm == VIOLATION_RESTRICTED_AREA:
            return "Xâm nhập khu vực nguy hiểm / vùng cấm"
        return f"Vi phạm an toàn lao động: {norm}"

    def get_rule_category(self, code: str) -> str:
        rule = self.get_rule(code)
        if rule:
            return rule.category
        norm = normalize_rule_code(code)
        if norm == VIOLATION_RESTRICTED_AREA or "COUNT" in norm:
            return RULE_CATEGORY_ZONE
        if "FIRE" in norm or "SMOKE" in norm or "SPILL" in norm:
            return RULE_CATEGORY_HAZARD
        if "FALL" in norm:
            return RULE_CATEGORY_BEHAVIOR
        return RULE_CATEGORY_PPE

    def get_default_severity(self, code: str) -> str:
        rule = self.get_rule(code)
        if rule:
            return rule.default_severity
        norm = normalize_rule_code(code)
        if norm == VIOLATION_RESTRICTED_AREA:
            return SEVERITY_CRITICAL
        if norm == VIOLATION_NO_HELMET:
            return SEVERITY_HIGH
        return SEVERITY_MEDIUM

    def build_class_alias_map(
        self,
        extra_supported_classes: Optional[Iterable[str]] = None,
    ) -> dict[str, str]:
        """Xây dựng bảng chuẩn hóa tên lớp YOLO -> tên lớp chuẩn project.

        QUAN TRỌNG: Đối với rule ở chế độ `ABSENCE` (phát hiện đồ bảo hộ dương tính như helmet,
        safety_vest, safety_gloves), tự động LOẠI TRỪ mọi alias mang tiền tố phủ định (`no_*`,
        `without_*`, `missing_*`) để không bao giờ ánh xạ nhầm nhãn `NO-Hardhat` thành `helmet`.
        """
        aliases: dict[str, str] = {
            "person": "person",
            "helmet": "helmet",
            "hardhat": "helmet",
            "safetyvest": "safety_vest",
            "vest": "safety_vest",
        }

        with self._lock:
            rules = list(self._rules.values())

        for rule in rules:
            if rule.is_archived:
                continue
            target_cls = rule.target_class
            if not target_cls:
                continue
            presence_mode = rule.presence_mode
            target_key = _norm_label_key(target_cls)
            if target_key:
                aliases[target_key] = target_cls

            raw_aliases = rule.ai_rule_metadata.get("aliases")
            if isinstance(raw_aliases, (list, tuple)):
                for raw_alias in raw_aliases:
                    alias_str = str(raw_alias or "").strip()
                    if not alias_str:
                        continue
                    if presence_mode == PRESENCE_MODE_ABSENCE and _is_negative_alias(alias_str):
                        continue
                    key = _norm_label_key(alias_str)
                    if key and key not in ("person",):
                        aliases[key] = target_cls

            extra_targets = rule.ai_rule_metadata.get("targetClasses", rule.ai_rule_metadata.get("target_classes"))
            if isinstance(extra_targets, (list, tuple)):
                for tc in extra_targets:
                    tc_clean = str(tc or "").strip().lower()
                    if not tc_clean:
                        continue
                    if presence_mode == PRESENCE_MODE_ABSENCE and _is_negative_alias(tc_clean):
                        continue
                    key = _norm_label_key(tc_clean)
                    if key:
                        aliases[key] = tc_clean

        if extra_supported_classes:
            for cls_name in extra_supported_classes:
                cleaned = str(cls_name or "").strip().lower()
                if not cleaned:
                    continue
                key = _norm_label_key(cleaned)
                if key and key not in aliases:
                    aliases[key] = cleaned

        return aliases

    def parse_effective_rule_item(self, raw: dict[str, Any]) -> Optional[EffectiveRuleConfig]:
        if not isinstance(raw, dict):
            return None
        code = normalize_rule_code(str(raw.get("code") or ""))
        if not code:
            return None
        cat_def = self.get_rule(code)

        def_params = cat_def.default_params if cat_def else {}
        ai_meta = dict(cat_def.ai_rule_metadata) if cat_def else {}
        inline_meta = raw.get("aiRuleMetadata", raw.get("ai_rule_metadata"))
        if isinstance(inline_meta, dict):
            ai_meta.update(inline_meta)

        schedules_raw = raw.get("schedules")
        schedules: list[RuleSchedule] = []
        if isinstance(schedules_raw, list):
            for s in schedules_raw:
                parsed_sched = RuleSchedule.from_dict(s) if isinstance(s, dict) else (s if isinstance(s, RuleSchedule) else None)
                if parsed_sched is not None:
                    schedules.append(parsed_sched)

        extra_raw = raw.get("extraParams", raw.get("extra_params"))
        extra_params = dict(extra_raw) if isinstance(extra_raw, dict) else {}

        raw_confirm = raw.get("confirmationSeconds", raw.get("confirmation_seconds"))
        if raw_confirm is None:
            raw_confirm = def_params.get("confirmationSeconds", 2.0)

        raw_cooldown = raw.get("cooldownSeconds", raw.get("cooldown_seconds"))
        if raw_cooldown is None:
            raw_cooldown = def_params.get("cooldownSeconds", DEFAULT_COOLDOWN_DURATION_S)

        raw_conf = raw.get("minConfidence", raw.get("min_confidence"))
        if raw_conf is None:
            raw_conf = def_params.get("minConfidence", DEFAULT_CONFIDENCE_THRESHOLD)

        raw_grace = raw.get("graceSeconds", raw.get("grace_seconds", def_params.get("graceSeconds")))
        grace_s = float(raw_grace) if raw_grace is not None else None

        raw_enabled = raw.get("enabled")
        if raw_enabled is None:
            raw_enabled = def_params.get("enabled", True)

        raw_severity = (
            raw.get("effectiveSeverity")
            or raw.get("effective_severity")
            or raw.get("severityOverride")
            or raw.get("severity_override")
            or raw.get("defaultSeverity")
            or (cat_def.default_severity if cat_def else self.get_default_severity(code))
        )

        return EffectiveRuleConfig(
            code=code,
            category=str(raw.get("category") or (cat_def.category if cat_def else self.get_rule_category(code))).upper(),
            display_name_vi=str(raw.get("displayNameVi", raw.get("display_name_vi")) or (cat_def.display_name_vi if cat_def else code)),
            display_name_en=str(raw.get("displayNameEn", raw.get("display_name_en")) or (cat_def.display_name_en if cat_def else code)),
            color_hex=str(raw.get("colorHex", raw.get("color_hex")) or (cat_def.color_hex if cat_def else "#ef4444")),
            ai_strategy_type=str(
                raw.get("aiStrategyType", raw.get("ai_strategy_type"))
                or (cat_def.ai_strategy_type if cat_def else STRATEGY_PPE_BODY_REGION)
            ).strip().upper(),
            ai_rule_metadata=ai_meta,
            enabled=bool(raw_enabled),
            confirmation_seconds=max(0.5, float(raw_confirm)),
            cooldown_seconds=max(1.0, float(raw_cooldown)),
            min_confidence=max(0.05, min(1.0, float(raw_conf))),
            grace_seconds=grace_s,
            effective_severity=str(raw_severity or SEVERITY_HIGH).upper(),
            schedules=schedules,
            extra_params=extra_params,
            model_supported=bool(raw.get("modelSupported", raw.get("model_supported", True))),
            effective_source=str(raw.get("effectiveSource", raw.get("effective_source", "CATALOG_DEFAULT"))),
            is_archived=bool(raw.get("isArchived", raw.get("is_archived", False))),
            sort_order=int(raw.get("sortOrder", raw.get("sort_order", cat_def.sort_order if cat_def else 0)) or 0),
        )

    def build_effective_rules_from_legacy(
        self,
        *,
        enable_no_helmet: bool = True,
        enable_no_vest: bool = True,
        enable_restricted_area: bool = True,
        helmet_confirmation_s: float = 2.0,
        vest_confirmation_s: float = 4.0,
        restricted_confirmation_s: Optional[float] = None,
        cooldown_s: float = 30.0,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> list[EffectiveRuleConfig]:
        eff_restricted_s = (
            float(restricted_confirmation_s)
            if restricted_confirmation_s is not None
            else float(helmet_confirmation_s)
        )
        items = [
            {
                "code": VIOLATION_NO_HELMET,
                "enabled": bool(enable_no_helmet),
                "confirmationSeconds": max(0.5, float(helmet_confirmation_s)),
                "cooldownSeconds": max(1.0, float(cooldown_s)),
                "minConfidence": max(0.05, min(1.0, float(confidence_threshold))),
            },
            {
                "code": VIOLATION_NO_VEST,
                "enabled": bool(enable_no_vest),
                "confirmationSeconds": max(0.5, float(vest_confirmation_s)),
                "cooldownSeconds": max(1.0, float(cooldown_s)),
                "minConfidence": max(0.05, min(1.0, float(confidence_threshold))),
            },
            {
                "code": VIOLATION_RESTRICTED_AREA,
                "enabled": bool(enable_restricted_area),
                "confirmationSeconds": max(0.5, eff_restricted_s),
                "cooldownSeconds": max(1.0, float(cooldown_s)),
                "minConfidence": max(0.05, min(1.0, float(confidence_threshold))),
            },
        ]
        out: list[EffectiveRuleConfig] = []
        for raw in items:
            parsed = self.parse_effective_rule_item(raw)
            if parsed is not None:
                out.append(parsed)
        return out


# Singleton dùng chung toàn AI Service
rule_catalog_registry = RuleCatalogRegistry()
