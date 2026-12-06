"""Drain3 template mining for the parser worker.

Turns a raw log line into (template pattern, extracted params). The template
id is the SHA-256 of the pattern so the same template found by any worker
instance maps to the same row — template identity must not depend on which
process mined it first.

Drain3 0.9.11 does not mask numbers by default, so numeric tokens are masked
BEFORE mining: a fresh cluster's pattern is then already the masked line,
which makes the stored pattern deterministic and independent of insertion
order (no "first line wins" artifacts).
"""

import hashlib
import re

from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

PARAM_SLOT = "<*>"

# Any token containing a digit is treated as a varying parameter. Device logs
# vary overwhelmingly in numbers (pids, ports, counts, IPs, timestamps); pure
# alphabetic words are stable message text.
_DIGIT_RE = re.compile(r"\S*\d\S*")


def mask_numbers(raw: str) -> str:
    """Replace digit-bearing tokens with the param slot, deterministically."""
    return _DIGIT_RE.sub(PARAM_SLOT, raw)


def new_template_miner() -> TemplateMiner:
    """In-memory Drain3 miner with fixed, committed parameters."""
    config = TemplateMinerConfig()
    config.drain_sim_th = 0.40
    config.drain_depth = 4
    config.ext_delimiters = " ,=:;()[]"
    return TemplateMiner(config=config)


def template_id_for(pattern: str) -> str:
    return hashlib.sha256(pattern.encode("utf-8")).hexdigest()


def extract_params(raw: str, pattern: str) -> dict[str, str]:
    """Extract the masked tokens from the raw line, aligned by position.

    Works on the number-masked form: a token is a param iff the masked raw
    token equals the slot marker and the original token does not. Token-count
    drift between raw and pattern returns no params rather than a misaligned
    guess — a wrong param value is worse than no params.
    """
    masked_raw = mask_numbers(raw).split()
    pattern_tokens = pattern.split()
    raw_tokens = raw.split()
    if len(masked_raw) != len(pattern_tokens) or len(raw_tokens) != len(pattern_tokens):
        return {}
    params: dict[str, str] = {}
    for i, slot in enumerate(pattern_tokens):
        if slot == PARAM_SLOT and raw_tokens[i] != PARAM_SLOT:
            params[str(len(params))] = raw_tokens[i]
    return params


def parse_line(miner: TemplateMiner, raw: str) -> tuple[str, str, dict[str, str]]:
    """Mine one line; returns (template_id, pattern, params).

    drain3 >= 0.9.11 returns a result dict (template_mined, cluster_id, ...)
    when metadata is attached, or the plain pattern string otherwise; both
    normalize to the pattern text.
    """
    result = miner.add_log_message(mask_numbers(raw))
    pattern = str(result["template_mined"]) if isinstance(result, dict) else str(result)
    return template_id_for(pattern), pattern, extract_params(raw, pattern)
