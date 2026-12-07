"""Output schema for the request-triage task.

Fictional company "Acme Patch" sells four product lines:
  - live_kernel_patching: apply Linux kernel security patches without rebooting
  - extended_os_support:  security patches for end-of-life operating systems and runtimes
  - library_patching:     live patching of shared libraries (e.g. glibc, OpenSSL)
  - enterprise_support:   long-term support contract for AlmaLinux / Rocky Linux
"""
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Product = Literal[
    "live_kernel_patching",
    "extended_os_support",
    "library_patching",
    "enterprise_support",
]

PRODUCT_ORDER = [
    "live_kernel_patching",
    "extended_os_support",
    "library_patching",
    "enterprise_support",
]

CANON = {
    "centos": "CentOS",
    "rhel": "RHEL",
    "red hat": "RHEL",
    "redhat": "RHEL",
    "red hat enterprise linux": "RHEL",
    "ubuntu": "Ubuntu",
    "debian": "Debian",
    "oracle linux": "Oracle Linux",
    "oracle": "Oracle Linux",
    "almalinux": "AlmaLinux",
    "alma linux": "AlmaLinux",
    "rocky linux": "Rocky Linux",
    "rocky": "Rocky Linux",
    "windows server": "Windows Server",
}
MAJOR_ONLY = {"CentOS", "RHEL", "Oracle Linux", "AlmaLinux", "Rocky Linux", "Debian"}

# Versions whose standard vendor support has ended (as of late 2026).
EOL = {
    "CentOS": {"6", "7", "8"},
    "RHEL": {"6", "7"},
    "Ubuntu": {"14.04", "16.04", "18.04", "20.04"},
    "Debian": {"9", "10"},
    "Oracle Linux": {"6", "7"},
}
# Versions still inside standard vendor support.
SUPPORTED = {
    "RHEL": {"8", "9"},
    "Ubuntu": {"22.04", "24.04"},
    "AlmaLinux": {"8", "9"},
    "Rocky Linux": {"8", "9"},
    "Debian": {"12", "13"},
    "Oracle Linux": {"8", "9"},
}
EOL_WORDS = re.compile(r"end[- ]of[- ]life|\beol\b|out of support|unsupported|no longer supported", re.I)


class System(BaseModel):
    name: str
    version: Optional[str] = None

    @field_validator("name")
    @classmethod
    def canonical_name(cls, v):
        v = v.strip()
        return CANON.get(v.lower(), v)

    @field_validator("version")
    @classmethod
    def clean_version(cls, v):
        if v is None:
            return None
        v = str(v).strip()
        return v or None

    def model_post_init(self, __context):
        """Normalize versions: major only for RHEL-family/Debian, YY.MM for Ubuntu."""
        v = self.version
        if v:
            if self.name in MAJOR_ONLY:
                v = v.split(".")[0]
            elif self.name == "Ubuntu":
                v = ".".join(v.split(".")[:2])
            elif self.name.lower() == "macos":
                v = None  # marketing names / numbers ("Ventura", "13") are not tracked
        self.version = v


class Triage(BaseModel):
    products: list[Product] = Field(default_factory=list)
    systems: list[System] = Field(default_factory=list)
    server_count: Optional[int] = Field(default=None, ge=1)
    reboot_constraint: Optional[bool] = None
    urgency: Literal["low", "medium", "high"] = "low"
    needs_human: bool = False

    @field_validator("products")
    @classmethod
    def canonical_order(cls, v):
        """Unique products in a fixed order, so labels are consistent."""
        return [p for p in PRODUCT_ORDER if p in set(v)]

    @field_validator("systems")
    @classmethod
    def sorted_systems(cls, v):
        uniq = {(s.name, s.version): s for s in v}
        return [uniq[k] for k in sorted(uniq, key=lambda k: (k[0], k[1] or ""))]


class Example(BaseModel):
    text: str = Field(min_length=10)
    label: Triage


def eol_consistent(ex: "Example") -> bool:
    """Check extended_os_support against the EOL table when the systems are known.

    - Any system version known to be end-of-life -> extended_os_support must be present.
    - All systems known to be supported          -> it must be absent, unless the text
      itself says the system is end-of-life / out of support.
    - Otherwise (unknown OS or version)          -> no opinion.
    """
    has = "extended_os_support" in ex.label.products
    systems = ex.label.systems
    if any(s.version in EOL.get(s.name, set()) for s in systems):
        return has
    if systems and all(s.version in SUPPORTED.get(s.name, set()) for s in systems):
        if not EOL_WORDS.search(ex.text):
            return not has
    return True


NO_REBOOT = re.compile(
    r"without (a )?(re)?boot|without (a )?restart|can'?t (re)?boot|cannot (re)?boot"
    r"|can'?t afford (re)?boot|cannot afford (re)?boot|no downtime|zero downtime|rebootless"
    r"|reboots? (are|is) (not an option|prohibited|restricted|a no-go|a nightmare|impossible)",
    re.I,
)


def reboot_consistent(ex: "Example") -> bool:
    """If the text clearly says reboots must be avoided, reboot_constraint must be True."""
    if NO_REBOOT.search(ex.text):
        return ex.label.reboot_constraint is True
    return True


def label_ok(ex: "Example") -> bool:
    """All rule-based consistency checks."""
    return eol_consistent(ex) and reboot_consistent(ex)
