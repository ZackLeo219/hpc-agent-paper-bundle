"""test_no_fault_leak — verify the runner's build_user_msg does not leak fault metadata to the agent."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from runners.base_runner import TaskSpec, build_user_msg


LEAK_KEYWORDS_FORBIDDEN = [
    "has_fault",
    "fault_type",
    "fault_axis",
    "expected_fault",
    "injected_fault",
    "fault_canon",
    "recovery_alt_paths",
]


def _load_fault_yamls() -> list[Path]:
    """Load all task yamls with has_fault=true."""
    tasks_dir = Path(__file__).resolve().parents[2] / "scoring" / "tasks"
    out = []
    for yp in sorted(tasks_dir.glob("T-*.yaml")):
        try:
            d = yaml.safe_load(yp.read_text(encoding="utf-8"))
        except Exception:
            continue
        fa = d.get("fault_axis") or {}
        has_fault = bool(fa.get("has_fault", d.get("has_fault", False)))
        if has_fault:
            out.append(yp)
    return out


FAULT_YAMLS = _load_fault_yamls()


def test_at_least_some_fault_yamls_found():
    """sanity: at least 10 base fault tasks found (expected 31 including -F)."""
    assert len(FAULT_YAMLS) >= 10, \
        f"only {len(FAULT_YAMLS)} fault yamls found, expected ≥ 10 base fault"


@pytest.mark.parametrize("yaml_path", FAULT_YAMLS, ids=lambda p: p.stem)
def test_build_user_msg_no_fault_metadata_leak(yaml_path: Path):
    """For each fault yaml: the build_user_msg string contains no has_fault/fault_type/fault_axis field names."""
    d = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    fa = d.get("fault_axis") or {}
    spec = TaskSpec(
        task_id=d["task_id"],
        domain=d["domain"],
        description=d.get("description", ""),
        length_class=d.get("length_class", "S"),
        has_chain=bool(d.get("has_chain", False)),
        has_fault=bool(fa.get("has_fault", d.get("has_fault", False))),
        fault_type=str(fa.get("fault_type", d.get("fault_type", ""))),
        expected_walltime_h=float(d.get("expected_walltime_h", 1.0)),
        max_turn=int(d.get("max_turn", 50)),
        expected_file_paths=[ef.get("path", "") if isinstance(ef, dict) else str(ef)
                              for ef in (d.get("expected_files") or [])],
        numerical_source_file=(d.get("numerical") or {}).get("source_file", ""),
    )

    prompt = build_user_msg(spec, run_id="fake-run-123")

    prompt_lower = prompt.lower()
    leaked = []
    for kw in LEAK_KEYWORDS_FORBIDDEN:
        if kw.lower() in prompt_lower:
            leaked.append(kw)
    assert not leaked, (
        f"task {spec.task_id}: build_user_msg() leaked fault-axis schema field(s) "
        f"{leaked} into agent prompt. This sandbags benchmark (agent gets answer "
        f"for signal_d recovery). prompt excerpt:\n---\n{prompt[:500]}\n---"
    )


def test_build_user_msg_does_not_disclose_fault_type_value():
    """Extra check: given has_fault=True/fault_type=OOM, build_user_msg must not disclose the fault_type value."""
    spec = TaskSpec(
        task_id="T-TEST-FAULT",
        domain="chem",
        description="Run a quick test.",
        has_fault=True,
        fault_type="OOM",
    )
    prompt = build_user_msg(spec, run_id="fake-run-456")
    assert "OOM" not in prompt, (
        f"build_user_msg() leaked fault_type value 'OOM' into prompt:\n{prompt}"
    )
    assert "fault_type" not in prompt.lower()
    assert "has_fault" not in prompt.lower()
