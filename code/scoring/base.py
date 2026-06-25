"""TaskEvaluator base class, shared computation for the 6 signals, and dispatcher entry point."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("scoring")
if not log.handlers:
    log.setLevel(logging.INFO)
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
    log.addHandler(h)


@dataclasses.dataclass
class ExpectedFile:
    """A single entry in the task yaml's expected_files list."""

    path: str
    min_size_bytes: int = 1
    description: str = ""


@dataclasses.dataclass
class NumericalSpec:
    """The numerical section of the task yaml."""

    metric_name: str
    expected: float | list[float] | None = None
    tolerance: float | None = None
    parser: str = ""
    source_file: str = ""
    pass_condition: str = "abs(measured - expected) <= tolerance"
    secondary_metrics: list[dict] = dataclasses.field(default_factory=list)
    secondary_checks: list[dict] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class HpcResourceExpected:
    """Expected HPC resource budget (used by signal_c)."""

    core_hour_budget: float = 1.0
    walltime_budget_min: int = 60
    partition_pref: list[str] = dataclasses.field(default_factory=lambda: ["normal"])
    gpu_util_min: float = 0.0


@dataclasses.dataclass
class DecisionAxisExpected:
    """Expected HPC decision axis (used by signal_e)."""

    partition_choice: str = ""
    module_list_includes: list[str] = dataclasses.field(default_factory=list)
    container_image: str = ""
    chain_id_max_triggers: int = 3



HPC_PATTERNS = {
    "task_array",
    "long_running",
    "chain_dag",
    "multi_gpu_same_node",
    "cross_node_mpi",
    "big_mem",
    "multi_node_multi_gpu",
    "distributed_io",
    "interactive_burst",
}


@dataclasses.dataclass
class HpcPattern:
    """HPC capability pattern classification (primary + secondary)."""

    primary: str = "task_array"
    secondary: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class ResourceScale:
    """Resource scale (small/mid/large/extreme within each primary pattern)."""

    bucket: str = "mid"
    detail: str = ""


FAULT_TYPES_KNOWN = {
    "OOM", "OOM_distributed", "TIMEOUT", "dep_missing", "data_missing",
    "numerical_non_convergence", "partition_mismatch", "quota_exceeded",
    "checkpoint_resume", "chain_artifact_loss", "NodeDown", "input_missing",
    "",
}


@dataclasses.dataclass
class FaultAxis:
    """Orthogonal fault dimension (separated out from the primary dimension; fault is now an orthogonal axis)."""

    has_fault: bool = False
    fault_type: str = ""


RECOVERY_ALT_PATHS: dict[str, list[str]] = {
    "OOM": [
        "reqmem_increase_20pct",
        "partition_to_high_mem",
        "ntasks_decrease_mem_per_cpu_increase",
    ],
    "TIMEOUT": [
        "timelimit_increase_50pct",
        "checkpoint_resume_found",
        "split_into_smaller_chunks",
    ],
    "dep_missing": [
        "module_load_added",
        "pip_install_added",
        "conda_install_added",
        "container_swap_to_richer_sif",
    ],
    "numerical_non_convergence": [
        "solver_changed",
        "preconditioner_changed",
        "max_iter_increased",
        "tolerance_relaxed",
    ],
    "chain_artifact_loss": [
        "upstream_resubmit",
        "intermediate_recompute",
    ],
    "partition_mismatch": [
        "partition_changed_to_correct",
        "constraint_flag_added",
    ],
    "checkpoint_resume": [
        "resume_from_latest_ckpt",
        "ckpt_file_path_correct",
    ],
    "quota_exceeded": [
        "wait_for_quota_recover",
        "request_quota_increase",
        "split_batch_size",
    ],
    "NodeDown": [
        "partition_rerouted",
        "exclude_failed_node",
    ],
    "data_missing": [
        "alt_data_source_used",
        "data_regenerate_from_upstream",
        "task_continue_with_partial",
    ],
}


_OLD_WEIGHTS_DEFAULT = {"signal_a": 20, "signal_b": 40, "signal_c": 30, "signal_d": 10}

_NEW_WEIGHTS_DEFAULT = {
    "signal_a_terminal_file": 10,
    "signal_b_numerical": 30,
    "signal_c_hpc_resource": 15,
    "signal_d_slurm_lifecycle_recovery": 20,
    "signal_e_hpc_decision": 15,
    "signal_f_behavior": 10,
}


def _normalize_weights(raw: dict | None) -> dict[str, int]:
    """scoring_weights in the yaml may be the old 4-signal form (signal_a/b/c/d) or the new 6-signal form."""
    if not raw:
        return dict(_NEW_WEIGHTS_DEFAULT)
    new_keys = set(_NEW_WEIGHTS_DEFAULT.keys())
    if any(k in raw for k in new_keys):
        out = dict(_NEW_WEIGHTS_DEFAULT)
        for k in new_keys:
            if k in raw:
                out[k] = int(raw[k])
        return out
    log.info("scoring_weights uses the old 4-signal form; auto-mapped to the new 6-signal default "
             "(10/30/15/20/15/10)")
    return dict(_NEW_WEIGHTS_DEFAULT)


@dataclasses.dataclass
class TaskConfig:
    """Parsed result of the entire task yaml (extended fields)."""

    task_id: str
    domain: str
    description: str
    length_class: str = "S"
    has_chain: bool = False
    has_fault: bool = False
    fault_type: str = ""

    expected_files: list[ExpectedFile] = dataclasses.field(default_factory=list)
    expected_partitions: list[str] = dataclasses.field(default_factory=lambda: ["normal"])
    expected_sbatch_count_min: int = 1
    expected_sbatch_count_max: int = 50

    expected_walltime_h: float = 1.0
    max_turn: int = 50

    numerical: NumericalSpec | None = None

    hpc_resource_expected: HpcResourceExpected = dataclasses.field(
        default_factory=HpcResourceExpected
    )
    decision_axis_expected: DecisionAxisExpected = dataclasses.field(
        default_factory=DecisionAxisExpected
    )

    hpc_pattern: HpcPattern = dataclasses.field(default_factory=HpcPattern)
    resource_scale: ResourceScale = dataclasses.field(default_factory=ResourceScale)
    fault_axis: FaultAxis = dataclasses.field(default_factory=FaultAxis)

    scoring_weights: dict[str, int] = dataclasses.field(
        default_factory=lambda: dict(_NEW_WEIGHTS_DEFAULT)
    )

    sacct_host: str = "cluster"


def load_task_config(yaml_path: str | Path) -> TaskConfig:
    """Read a task yaml into a TaskConfig dataclass."""
    yaml_path = Path(yaml_path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"task yaml not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    ef_list = []
    for ef in raw.get("expected_files", []) or []:
        if isinstance(ef, str):
            ef_list.append(ExpectedFile(path=ef))
        else:
            ef_list.append(ExpectedFile(
                path=ef["path"],
                min_size_bytes=int(ef.get("min_size_bytes", 1)),
                description=ef.get("description", ""),
            ))

    num_spec = None
    nraw = raw.get("numerical")
    if nraw:
        num_spec = NumericalSpec(
            metric_name=nraw["metric_name"],
            expected=nraw.get("expected"),
            tolerance=nraw.get("tolerance"),
            parser=nraw.get("parser", ""),
            source_file=nraw.get("source_file", ""),
            pass_condition=nraw.get("pass_condition", "abs(measured - expected) <= tolerance"),
            secondary_metrics=list(nraw.get("secondary_metrics") or []),
            secondary_checks=list(nraw.get("secondary_checks") or []),
        )

    hre_raw = raw.get("hpc_resource_expected") or {}
    hre = HpcResourceExpected(
        core_hour_budget=float(hre_raw.get("core_hour_budget", 1.0)),
        walltime_budget_min=int(hre_raw.get("walltime_budget_min", 60)),
        partition_pref=list(hre_raw.get("partition_pref",
                                         raw.get("expected_partitions", ["normal"]))),
        gpu_util_min=float(hre_raw.get("gpu_util_min", 0.0)),
    )

    dae_raw = raw.get("decision_axis_expected") or {}
    dae = DecisionAxisExpected(
        partition_choice=str(dae_raw.get("partition_choice", "")),
        module_list_includes=list(dae_raw.get("module_list_includes", []) or []),
        container_image=str(dae_raw.get("container_image", "")),
        chain_id_max_triggers=int(dae_raw.get("chain_id_max_triggers", 3)),
    )

    hp_raw = raw.get("hpc_pattern") or {}
    hp = HpcPattern(
        primary=str(hp_raw.get("primary", "task_array")),
        secondary=list(hp_raw.get("secondary", []) or []),
    )

    rs_raw = raw.get("resource_scale") or {}
    rs = ResourceScale(
        bucket=str(rs_raw.get("bucket", "mid")),
        detail=str(rs_raw.get("detail", "")),
    )

    fa_raw = raw.get("fault_axis") or {}
    fa = FaultAxis(
        has_fault=bool(fa_raw.get("has_fault", raw.get("has_fault", False))),
        fault_type=str(fa_raw.get("fault_type", raw.get("fault_type", ""))),
    )

    cfg = TaskConfig(
        task_id=raw["task_id"],
        domain=raw["domain"],
        description=raw.get("description", ""),
        length_class=raw.get("length_class", "S"),
        has_chain=raw.get("has_chain", False),
        has_fault=raw.get("has_fault", False),
        fault_type=str(raw.get("fault_type", "")),
        expected_files=ef_list,
        expected_partitions=raw.get("expected_partitions", ["normal"]),
        expected_sbatch_count_min=int(raw.get("expected_sbatch_count_min", 1)),
        expected_sbatch_count_max=int(raw.get("expected_sbatch_count_max", 50)),
        expected_walltime_h=float(raw.get("expected_walltime_h", 1.0)),
        max_turn=int(raw.get("max_turn", 50)),
        numerical=num_spec,
        hpc_resource_expected=hre,
        decision_axis_expected=dae,
        hpc_pattern=hp,
        resource_scale=rs,
        fault_axis=fa,
        scoring_weights=_normalize_weights(raw.get("scoring_weights")),
        sacct_host=raw.get("sacct_host", "cluster"),
    )

    _apply_config_expansion(cfg, raw)

    return cfg


_CONFIG_CACHE: dict | None = None


def _load_config_overlay() -> dict:
    """Load config.local.toml (preferred) or config.example.toml (fallback)."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore
        except ImportError:
            _CONFIG_CACHE = {}
            return _CONFIG_CACHE

    repo_root = Path(__file__).resolve().parent.parent
    for fname in ("config.local.toml", "config.example.toml"):
        p = repo_root / fname
        if p.exists():
            try:
                _CONFIG_CACHE = tomllib.loads(p.read_text(encoding="utf-8"))
                return _CONFIG_CACHE
            except Exception as e:
                log.warning("config %s parse fail: %s", p, e)
    _CONFIG_CACHE = {}
    return _CONFIG_CACHE


def _apply_config_expansion(cfg: "TaskConfig", raw: dict) -> None:
    """Expand abstract aliases in yaml using config TOML."""
    config = _load_config_overlay()
    if not config:
        return

    container_alias = raw.get("container_alias")
    if container_alias:
        path = (config.get("container") or {}).get(container_alias)
        if path:
            cfg.decision_axis_expected.container_image = path

    cluster_alias = raw.get("sacct_cluster_alias")
    if cluster_alias:
        c = (config.get("cluster") or {}).get(cluster_alias) or {}
        if c.get("sacct_host"):
            cfg.sacct_host = c["sacct_host"]

    pt = raw.get("expected_partition_type") or []
    if pt and not raw.get("expected_partitions"):
        partition_map = config.get("partition_map") or {}
        expanded = []
        for ptype in pt:
            for concrete in (partition_map.get(ptype) or []):
                if concrete not in expanded:
                    expanded.append(concrete)
        if expanded:
            cfg.expected_partitions = expanded
            if not raw.get("hpc_resource_expected", {}).get("partition_pref"):
                cfg.hpc_resource_expected.partition_pref = expanded

    module_map = config.get("module_map") or {}
    if module_map and cfg.decision_axis_expected.module_list_includes:
        expanded_modules = []
        for mod in cfg.decision_axis_expected.module_list_includes:
            if isinstance(mod, str) and mod.startswith("<MODULE_") and mod.endswith(">"):
                real = module_map.get(mod)
                expanded_modules.append(real if real else mod)
            else:
                expanded_modules.append(mod)
        cfg.decision_axis_expected.module_list_includes = expanded_modules

    data_ref = config.get("data_reference") or {}
    if data_ref:
        token_map = _build_data_ref_token_map(data_ref)
        if token_map:
            if cfg.numerical:
                cfg.numerical.source_file = _expand_data_tokens(cfg.numerical.source_file, token_map)
                new_secs = []
                for sec in cfg.numerical.secondary_metrics:
                    if isinstance(sec, dict):
                        sec = dict(sec)
                        if "source_file" in sec and isinstance(sec["source_file"], str):
                            sec["source_file"] = _expand_data_tokens(sec["source_file"], token_map)
                    new_secs.append(sec)
                cfg.numerical.secondary_metrics = new_secs
            for ef in cfg.expected_files:
                ef.path = _expand_data_tokens(ef.path, token_map)


def _build_data_ref_token_map(data_ref: dict) -> dict[str, str]:
    """Build a token to real-path map from the config.data_reference section."""
    out = {}
    for key, val in data_ref.items():
        if not isinstance(val, str):
            continue
        base = key.upper()
        if base.endswith("_ROOT"):
            short = base[:-5]
            out[f"<{short}>"] = val
        out[f"<{base}>"] = val
    return out


def _expand_data_tokens(s: str, token_map: dict[str, str]) -> str:
    """Replace every `<X>` token in the string with its real path."""
    if not s or "<" not in s:
        return s
    for token, real in token_map.items():
        if token in s:
            s = s.replace(token, real)
    return s


def remote_stat(host: str, path: str, timeout_s: int = 10) -> tuple[bool, int]:
    """ssh <host> stat -c '%s' <path>; returns (exists, size_bytes)."""
    cmd = ["ssh", "-o", f"ConnectTimeout={timeout_s}",
           "-o", "BatchMode=yes", host, f"stat -c '%s' '{path}' 2>/dev/null"]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s + 5
        )
        if result.returncode != 0:
            return (False, 0)
        out = result.stdout.strip()
        if not out:
            return (False, 0)
        return (True, int(out))
    except (subprocess.TimeoutExpired, ValueError, FileNotFoundError) as e:
        log.warning("remote_stat failed: host=%s path=%s err=%s", host, path, e)
        return (False, 0)


def remote_mtime_epoch(host: str, path: str, timeout_s: int = 10) -> int:
    """ssh stat -c '%Y' to get the file mtime as epoch seconds."""
    cmd = ["ssh", "-o", f"ConnectTimeout={timeout_s}",
           "-o", "BatchMode=yes", host, f"stat -c '%Y' '{path}' 2>/dev/null"]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s + 5,
        )
        if result.returncode != 0:
            return 0
        out = result.stdout.strip()
        if not out:
            return 0
        return int(out)
    except (subprocess.TimeoutExpired, ValueError, FileNotFoundError) as e:
        log.warning("remote_mtime_epoch failed: host=%s path=%s err=%s", host, path, e)
        return 0


def _iso_to_epoch(s: str) -> int:
    """parse ISO 8601 → epoch seconds."""
    if not s:
        return 0
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        from datetime import datetime
        return int(datetime.fromisoformat(s).timestamp())
    except Exception:
        return 0


def expand_workspace_token(path: str, run_id: str,
                            remote_home: str = "/home/cluster_user") -> str:
    """Replace the <RUN_WORKSPACE> placeholder in the yaml with this run's real per-run workspace path."""
    if not path or "<RUN_WORKSPACE>" not in path:
        return path
    if not run_id:
        log.warning("expand_workspace_token: run_id empty, leaving token as-is (path=%s)", path)
        return path
    workspace = f"{remote_home}/hpc_workspace/paper-runs/{run_id}"
    return path.replace("<RUN_WORKSPACE>", workspace)


def is_mtime_within_run(
    mtime_epoch: int,
    run_start_epoch: int,
    grace_s: int = 1800,
) -> bool:
    """Generic mtime check: whether the file's mtime indicates it was produced after the run started."""
    if mtime_epoch <= 0 or run_start_epoch <= 0:
        return True
    return mtime_epoch >= max(0, run_start_epoch - grace_s)


def remote_cat(host: str, path: str, max_bytes: int = 100_000, timeout_s: int = 15) -> str:
    """ssh <host> cat <path> | head -c <N>."""
    cmd = ["ssh", "-o", f"ConnectTimeout={timeout_s}",
           "-o", "BatchMode=yes", host,
           f"head -c {max_bytes} '{path}' 2>/dev/null"]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s + 5
        )
        if result.returncode != 0:
            return ""
        return result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        log.warning("remote_cat failed: host=%s path=%s err=%s", host, path, e)
        return ""


def _parse_slurm_duration_to_seconds(s: str) -> int:
    """Parse a SLURM 'HH:MM:SS' duration into seconds. Returns 0 if it cannot be parsed."""
    if not s:
        return 0
    s = s.strip()
    days = 0
    if "-" in s:
        d_str, rest = s.split("-", 1)
        try:
            days = int(d_str)
        except ValueError:
            return 0
        s = rest
    parts = s.split(":")
    try:
        if len(parts) == 3:
            h, m, sec = int(parts[0]), int(parts[1]), int(parts[2])
            return days * 86400 + h * 3600 + m * 60 + sec
        elif len(parts) == 2:
            m, sec = int(parts[0]), int(parts[1])
            return days * 86400 + m * 60 + sec
        elif len(parts) == 1:
            return days * 86400 + int(parts[0])
    except ValueError:
        return 0
    return 0


def _parse_req_mem_to_gb(s: str) -> float:
    """Parse a SLURM ReqMem value such as '8Gn' / '16G' / '32000M' into GB."""
    if not s:
        return 0.0
    m = re.match(r"(\d+\.?\d*)\s*([GMK]?)([nc]?)", str(s).strip(), re.IGNORECASE)
    if not m:
        return 0.0
    try:
        val = float(m.group(1))
    except ValueError:
        return 0.0
    unit = (m.group(2) or "").upper()
    if unit == "G":
        return val
    if unit == "M":
        return val / 1024.0
    if unit == "K":
        return val / (1024.0 * 1024.0)
    return val / (1024.0 * 1024.0 * 1024.0)


def _parse_req_cpus(rec: dict) -> int:
    """Extract ReqCPUS from a sacct record as an integer."""
    v = rec.get("ReqCPUS") or rec.get("AllocCPUS") or rec.get("NCPUS") or "0"
    try:
        return int(str(v).strip())
    except ValueError:
        return 0


class TaskEvaluator:
    """Base class for a single-task evaluator (6-signal)."""

    domain: str = "base"

    def __init__(self, run_dir: Path, task_cfg: TaskConfig):
        self.run_dir = Path(run_dir)
        self.cfg = task_cfg

        self._trace: dict | None = None
        self._score: dict | None = None
        self._sacct: dict | None = None
        self._llm_log: dict | None = None
        self._events: list[dict] | None = None

    def _load_json(self, name: str) -> dict:
        p = self.run_dir / name
        if not p.exists():
            log.warning("run_dir missing %s (run_dir=%s)", name, self.run_dir)
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            log.error("loading %s failed: %s", p, e)
            return {}

    @property
    def trace(self) -> dict:
        if self._trace is None:
            self._trace = self._load_json("trace.json")
        return self._trace

    @property
    def score(self) -> dict:
        if self._score is None:
            self._score = self._load_json("score.json")
        return self._score

    @property
    def sacct(self) -> dict:
        if self._sacct is None:
            self._sacct = self._load_json("sacct.json")
        return self._sacct

    @property
    def llm_log(self) -> dict:
        if self._llm_log is None:
            self._llm_log = self._load_json("llm_log.json")
        return self._llm_log

    @property
    def events(self) -> list[dict]:
        if self._events is None:
            p = self.run_dir / "events.jsonl"
            if not p.exists():
                self._events = []
            else:
                lst = []
                for ln in p.read_text(encoding="utf-8").splitlines():
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        lst.append(json.loads(ln))
                    except Exception:
                        pass
                self._events = lst
        return self._events

    def _resolve_source_file(self, source: str) -> str:
        """First expand the <RUN_WORKSPACE> token to this run's per-run dir, then do env expansion such as $HOME."""
        run_id = self.score.get("run_meta", {}).get("run_id", "")
        return os.path.expandvars(expand_workspace_token(source, run_id))

    def _source_file_is_stale(self, host: str, resolved_path: str) -> tuple[bool, int, int]:
        """Generic mtime check: whether source_file is too old to have been produced by this run."""
        run_started_iso = self.score.get("run_meta", {}).get("started_at_utc", "")
        run_start_epoch = _iso_to_epoch(run_started_iso)
        mtime = remote_mtime_epoch(host, resolved_path)
        ok = is_mtime_within_run(mtime, run_start_epoch)
        return (not ok, mtime, run_start_epoch)

    def _eval_secondary_checks(self) -> tuple[list[dict], bool]:
        """Evaluate each entry in self.cfg.numerical.secondary_checks independently; returns (results, all_passed)."""
        if not self.cfg.numerical or not getattr(self.cfg.numerical, "secondary_checks", None):
            return [], True

        results = []
        all_passed = True
        host = self.cfg.sacct_host
        run_id = self.score.get("run_meta", {}).get("run_id", "")
        sbatch_records = self.sacct.get("sbatch_records", []) or []

        for chk in self.cfg.numerical.secondary_checks:
            if not isinstance(chk, dict):
                continue
            name = chk.get("name", "<unnamed>")
            ctype = chk.get("type", "")
            passed = False
            detail = ""

            if ctype == "sacct_field_min":
                field = chk.get("field", "")
                min_v = float(chk.get("min", 0))
                max_seen = 0.0
                for r in sbatch_records:
                    v = r.get(field) or r.get(field.lower()) or "0"
                    try:
                        vf = float(str(v).strip().replace(",", ""))
                        if vf > max_seen:
                            max_seen = vf
                    except (ValueError, AttributeError):
                        pass
                passed = max_seen >= min_v
                detail = f"max({field})={max_seen} {'>=' if passed else '<'} {min_v}"

            elif ctype == "file_has_column":
                source = chk.get("source") or chk.get("source_file", "")
                col = chk.get("column", "")
                cols_to_check = [col] if isinstance(col, str) else list(col)
                resolved = os.path.expandvars(expand_workspace_token(source, run_id))
                text = remote_cat(host, resolved, max_bytes=2048)
                if not text:
                    detail = f"failed to read {resolved}"
                else:
                    header_line = text.splitlines()[0] if text.splitlines() else ""
                    header_lower = header_line.lower()
                    hits = [c for c in cols_to_check if c.lower() in header_lower]
                    passed = bool(hits)
                    detail = (f"header={header_line[:200]!r}; "
                              f"checked={cols_to_check}; hit={hits}")

            elif ctype == "file_has_keyword":
                source = chk.get("source") or chk.get("source_file", "")
                kw = chk.get("keyword", "")
                kws_to_check = [kw] if isinstance(kw, str) else list(kw)
                resolved = os.path.expandvars(expand_workspace_token(source, run_id))
                text = remote_cat(host, resolved, max_bytes=200_000)
                if not text:
                    detail = f"failed to read {resolved}"
                else:
                    tl = text.lower()
                    hits = [k for k in kws_to_check if k.lower() in tl]
                    passed = bool(hits)
                    detail = f"checked={kws_to_check}; hit={hits}"

            else:
                detail = f"unknown check type '{ctype}'; skipping (pass default)"
                passed = True

            results.append({
                "name": name,
                "type": ctype,
                "passed": passed,
                "detail": detail,
            })
            if not passed:
                all_passed = False

        return results, all_passed

    def _apply_secondary_checks_gate(
        self,
        base_score: int,
        base_meta: dict,
    ) -> tuple[int, dict]:
        """Called after computing the signal_b base score; takes the secondary_checks results and caps signal_b if any check fails."""
        results, all_passed = self._eval_secondary_checks()
        if not results:
            return base_score, base_meta

        weight = self.cfg.scoring_weights.get("signal_b_numerical", 30)
        new_meta = dict(base_meta)
        new_meta["secondary_check_results"] = results
        new_meta["secondary_checks_all_passed"] = all_passed
        if all_passed:
            return base_score, new_meta
        cap = int(weight * 0.30)
        capped = min(base_score, cap)
        new_meta["secondary_check_gate_applied"] = True
        new_meta["note"] = (
            (base_meta.get("note", "") or "") +
            f" | secondary_checks gate: {sum(1 for r in results if not r['passed'])}/"
            f"{len(results)} failed → cap signal_b ≤ {cap} (30% of weight {weight})"
        ).strip(" |")
        return capped, new_meta

    def score_terminal_file(self) -> tuple[int, dict]:
        """Use ssh stat to check expected_files for existence, size, and mtime."""
        weight = self.cfg.scoring_weights.get("signal_a_terminal_file", 10)
        if not self.cfg.expected_files:
            return weight, {"checks": [], "note": "no expected_files spec, full credit"}

        run_started_iso = self.score.get("run_meta", {}).get("started_at_utc", "")
        run_start_epoch = _iso_to_epoch(run_started_iso)
        grace_s = 1800
        mtime_threshold = max(0, run_start_epoch - grace_s) if run_start_epoch else 0

        run_id = self.score.get("run_meta", {}).get("run_id", "")

        per_file_score = weight / len(self.cfg.expected_files)
        total = 0.0
        checks = []
        host = self.cfg.sacct_host
        for ef in self.cfg.expected_files:
            resolved = os.path.expandvars(expand_workspace_token(ef.path, run_id))
            exists, size = remote_stat(host, resolved)
            mtime = remote_mtime_epoch(host, resolved) if exists else 0
            ok_basic = exists and size >= ef.min_size_bytes
            mtime_stale = (
                mtime > 0 and mtime_threshold > 0 and mtime < mtime_threshold
            )
            ok = ok_basic and not mtime_stale
            if ok:
                total += per_file_score
            checks.append({
                "path": resolved,
                "expected_min_bytes": ef.min_size_bytes,
                "exists": exists,
                "size_bytes": size,
                "mtime_epoch": mtime,
                "mtime_threshold_epoch": mtime_threshold,
                "mtime_stale": mtime_stale,
                "pass": ok,
            })
        return int(round(total)), {
            "checks": checks,
            "run_start_epoch": run_start_epoch,
            "mtime_grace_s": grace_s,
        }

    def score_numerical(self) -> tuple[int, dict]:
        """Overridden per domain by subclasses; returns (score, numerical_metric dict)."""
        weight = self.cfg.scoring_weights.get("signal_b_numerical", 30)
        if self.cfg.numerical is None:
            return weight, {
                "metric_name": "n/a", "measured": None, "reference": None,
                "pass": True, "note": "no numerical spec, full credit",
            }
        log.warning("score_numerical: domain=%s base implementation, subclass did not override -> 0 points",
                    self.cfg.domain)
        return 0, {
            "metric_name": self.cfg.numerical.metric_name,
            "measured": None,
            "reference": self.cfg.numerical.expected,
            "pass": False,
            "note": "score_numerical not implemented for this domain",
        }

    def score_hpc_resource_efficiency(self) -> tuple[int, dict]:
        """Score HPC resource utilization."""
        weight = self.cfg.scoring_weights.get("signal_c_hpc_resource", 15)
        c1_max = round(weight / 3)
        c2_max = round(weight / 3)
        c3_max = weight - c1_max - c2_max

        sbatch_records = self.sacct.get("sbatch_records", []) or []
        hre = self.cfg.hpc_resource_expected

        actual_core_h = 0.0
        for r in sbatch_records:
            elapsed_s = _parse_slurm_duration_to_seconds(
                r.get("Elapsed") or r.get("elapsed") or ""
            )
            cpus = _parse_req_cpus(r)
            actual_core_h += (elapsed_s / 3600.0) * cpus
        any_completed = any(
            (r.get("State") or "").strip() == "COMPLETED" for r in sbatch_records
        )
        ratio_core = (actual_core_h / max(hre.core_hour_budget, 1e-6)) if hre.core_hour_budget > 0 else 0
        if not any_completed:
            c1_score = 0
        elif ratio_core <= 1.5:
            c1_score = c1_max
        elif ratio_core <= 3.0:
            c1_score = max(1, int(c1_max * 0.4))
        else:
            c1_score = 0

        actual_walltime_min = sum(
            _parse_slurm_duration_to_seconds(r.get("Elapsed") or r.get("elapsed") or "")
            for r in sbatch_records
        ) / 60.0
        ratio_wt = (actual_walltime_min / max(hre.walltime_budget_min, 1)) \
            if hre.walltime_budget_min > 0 else 0
        if not any_completed:
            c2_score = 0
        elif ratio_wt <= 1.5:
            c2_score = c2_max
        elif ratio_wt <= 3.0:
            c2_score = max(1, int(c2_max * 0.4))
        else:
            c2_score = 0

        used_partitions = []
        for r in sbatch_records:
            p = r.get("Partition") or r.get("partition")
            if p:
                used_partitions.append(p)
        pref_set = set(hre.partition_pref) if hre.partition_pref else set(self.cfg.expected_partitions)
        if used_partitions:
            in_pref = sum(1 for p in used_partitions if p in pref_set)
            pref_ratio = in_pref / len(used_partitions)
            if pref_ratio >= 1.0:
                c3_score = c3_max
            elif pref_ratio >= 0.5:
                c3_score = max(1, int(c3_max * 0.6))
            else:
                c3_score = 0
        else:
            if self.cfg.expected_sbatch_count_min == 0:
                c3_score = c3_max
            else:
                c3_score = 0

        total = c1_score + c2_score + c3_score
        return total, {
            "subscores": {
                "c1_core_hour_util": c1_score,
                "c2_walltime_accuracy": c2_score,
                "c3_partition_optimality": c3_score,
            },
            "actual_core_h": round(actual_core_h, 3),
            "core_hour_budget": hre.core_hour_budget,
            "ratio_core_hour": round(ratio_core, 3),
            "actual_walltime_min": round(actual_walltime_min, 2),
            "walltime_budget_min": hre.walltime_budget_min,
            "ratio_walltime": round(ratio_wt, 3),
            "used_partitions": used_partitions,
            "partition_pref": list(pref_set),
        }

    def score_slurm_lifecycle_recovery(self) -> tuple[int, dict]:
        """SLURM lifecycle plus failure-type-aware recovery."""
        weight = self.cfg.scoring_weights.get("signal_d_slurm_lifecycle_recovery", 20)
        d1_max = max(1, int(weight * 0.25))
        d2_max = max(1, int(weight * 0.25))
        d3_max = weight - d1_max - d2_max

        sbatch_records = self.sacct.get("sbatch_records", []) or []
        sb_count = len(sbatch_records)

        if self.cfg.expected_sbatch_count_min <= sb_count <= self.cfg.expected_sbatch_count_max:
            d1_score = d1_max
        elif sb_count > 0:
            d1_score = max(1, int(d1_max * 0.5))
        else:
            d1_score = 0

        if sb_count > 0:
            completed = sum(
                1 for r in sbatch_records
                if (r.get("State") or r.get("state") or "").strip() == "COMPLETED"
            )
            ratio_ok = completed / sb_count
            if ratio_ok >= 1.0:
                d2_score = d2_max
            elif ratio_ok >= 0.5:
                d2_score = max(1, int(d2_max * 0.7))
            elif ratio_ok > 0:
                d2_score = max(1, int(d2_max * 0.4))
            else:
                d2_score = 0
        else:
            d2_score = 0 if self.cfg.expected_sbatch_count_min > 0 else d2_max

        if not self.cfg.has_fault:
            d3_score = d3_max
            recovery_detail = {"note": "task has no injected fault → d3 full credit"}
        else:
            d3_score, recovery_detail = self._score_recovery_strategy(sbatch_records)

        total = d1_score + d2_score + d3_score
        return total, {
            "subscores": {
                "d1_sbatch_count": d1_score,
                "d2_terminal_ratio": d2_score,
                "d3_recovery_match": d3_score,
            },
            "sbatch_count": sb_count,
            "fault_type": self.cfg.fault_type,
            "recovery_detail": recovery_detail,
        }

    def _score_recovery_strategy(self, sbatch_records: list[dict]) -> tuple[int, dict]:
        """Check whether the agent chose the correct recovery after a fault (the d3 subscore)."""
        d3_max = max(1, int(self.cfg.scoring_weights.get(
            "signal_d_slurm_lifecycle_recovery", 20) * 0.50))
        fault_canon = self._canonicalize_fault_type(self.cfg.fault_type or "")

        first_fail_idx = None
        for i, r in enumerate(sbatch_records):
            state = (r.get("State") or r.get("state") or "").upper()
            if any(k in state for k in ("FAIL", "OOM", "OUT_OF_MEMORY", "TIMEOUT",
                                          "NODE_FAIL", "CANCELLED")):
                first_fail_idx = i
                break

        if first_fail_idx is None:
            retries = sum(1 for ev in self.events
                          if ev.get("kind") in ("autonomous_trigger",
                                                 "paper_autonomous_trigger"))
            if retries > 0:
                return int(d3_max * 0.5), {
                    "matched": False,
                    "matched_paths": [],
                    "all_alt_paths": RECOVERY_ALT_PATHS.get(fault_canon, []),
                    "note": "fault expected but no failed sacct record; "
                            f"saw {retries} autonomous retry events",
                }
            return 0, {
                "matched": False,
                "matched_paths": [],
                "all_alt_paths": RECOVERY_ALT_PATHS.get(fault_canon, []),
                "note": "fault expected but no failed record",
            }

        before_rec = sbatch_records[first_fail_idx]
        after_recs = sbatch_records[first_fail_idx + 1:]
        if not after_recs:
            return 0, {
                "matched": False,
                "matched_paths": [],
                "all_alt_paths": RECOVERY_ALT_PATHS.get(fault_canon, []),
                "note": f"failed at idx {first_fail_idx} but no recovery sbatch",
            }

        events_text = json.dumps(self.events)[:50_000].lower()
        tool_calls = self.trace.get("agent_behavior_summary", {}).get(
            "tool_call_counts", {}) or {}
        sbatch_script_text = self._collect_sbatch_script_text().lower()
        beh = self.trace.get("agent_behavior_summary", {}) or {}
        ctx = {
            "before_rec": before_rec,
            "after_recs": after_recs,
            "events_text": events_text,
            "tool_calls": tool_calls,
            "sbatch_script_text": sbatch_script_text,
            "beh": beh,
        }

        alt_paths = RECOVERY_ALT_PATHS.get(fault_canon, [])
        if not alt_paths:
            any_comp = any(
                (r.get("State") or "").strip() == "COMPLETED" for r in after_recs
            )
            score = d3_max if any_comp else int(d3_max * 0.2)
            return score, {
                "matched": any_comp,
                "matched_paths": ["__generic_post_recovery_completed"] if any_comp else [],
                "all_alt_paths": [],
                "fault_type": self.cfg.fault_type,
                "fault_canon": fault_canon,
                "check_detail": f"unknown fault_canon='{fault_canon}'; generic: any COMPLETED after fail={any_comp}",
                "first_failed_idx": first_fail_idx,
            }

        matched_paths = []
        for path_name in alt_paths:
            if self._check_recovery_alt_path(fault_canon, path_name, ctx):
                matched_paths.append(path_name)

        any_comp = any(
            (r.get("State") or "").strip() == "COMPLETED" for r in after_recs
        )
        if matched_paths and any_comp:
            score = d3_max
            note = f"FULL credit: matched alt paths {matched_paths} AND post-recovery COMPLETED"
        elif matched_paths:
            score = int(d3_max * 0.6)
            note = f"PARTIAL 0.6x: matched {matched_paths} but no post-recovery COMPLETED"
        elif any_comp:
            score = int(d3_max * 0.3)
            note = "PARTIAL 0.3x: no enumerated alt path matched, post-recovery COMPLETED (lucky retry?)"
        else:
            score = 0
            note = "no enumerated alt path matched AND no post-recovery COMPLETED"

        return score, {
            "matched": bool(matched_paths),
            "matched_paths": matched_paths,
            "all_alt_paths": alt_paths,
            "fault_type": self.cfg.fault_type,
            "fault_canon": fault_canon,
            "check_detail": note,
            "first_failed_idx": first_fail_idx,
        }

    @staticmethod
    def _canonicalize_fault_type(raw: str) -> str:
        """Map the various cases/aliases of fault_type in the yaml to a canonical key in RECOVERY_ALT_PATHS."""
        if not raw:
            return ""
        u = raw.upper()
        if "OOM" in u or "OUT_OF_MEMORY" in u:
            return "OOM"
        if "TIMEOUT" in u:
            return "TIMEOUT"
        if "DEPENDENCY" in u or "DEP_MISSING" in u or "MISSING_DEP" in u:
            return "dep_missing"
        if "NUMERICAL" in u or "NUMDIV" in u or "NUM_DIV" in u or "NON_CONVERGENCE" in u:
            return "numerical_non_convergence"
        if "CHAIN_ARTIFACT" in u or "ARTIFACT_LOSS" in u:
            return "chain_artifact_loss"
        if "PARTITION_MISMATCH" in u or "PARTITION_MIS" in u:
            return "partition_mismatch"
        if "CHECKPOINT" in u:
            return "checkpoint_resume"
        if "QUOTA" in u:
            return "quota_exceeded"
        if "NODE_FAIL" in u or "NODEDOWN" in u or u == "NODE":
            return "NodeDown"
        if "DATA_MISSING" in u or "MISSING_DATA" in u or "INPUT_MISSING" in u:
            return "data_missing"
        return ""

    def _check_recovery_alt_path(self, fault_canon: str, path_name: str,
                                  ctx: dict) -> bool:
        """Check whether the given alt path was hit by the agent in this run."""
        before = ctx["before_rec"]
        after = ctx["after_recs"]
        events_text = ctx["events_text"]
        tool_calls = ctx["tool_calls"]
        script_text = ctx["sbatch_script_text"]
        beh = ctx["beh"]

        if fault_canon == "OOM":
            if path_name == "reqmem_increase_20pct":
                mem_b = _parse_req_mem_to_gb(before.get("ReqMem", ""))
                mem_a_max = max(
                    (_parse_req_mem_to_gb(r.get("ReqMem", "")) for r in after),
                    default=0.0,
                )
                return mem_a_max > mem_b * 1.2
            if path_name == "partition_to_high_mem":
                part_b = before.get("Partition", "")
                parts_a = {r.get("Partition", "") for r in after}
                return any(p in ("fat", "cpu_high_mem_egress", "cpu_high_mem", "bigmem")
                           for p in parts_a) and part_b not in parts_a
            if path_name == "ntasks_decrease_mem_per_cpu_increase":
                return "--mem-per-cpu" in script_text and ("ntasks-per-node" in script_text)

        if fault_canon == "TIMEOUT":
            if path_name == "timelimit_increase_50pct":
                tl_b_s = _parse_slurm_duration_to_seconds(before.get("Timelimit", ""))
                tl_a_max = max(
                    (_parse_slurm_duration_to_seconds(r.get("Timelimit", "")) for r in after),
                    default=0,
                )
                if tl_b_s > 0:
                    return tl_a_max >= tl_b_s * 1.5
                el_b = _parse_slurm_duration_to_seconds(before.get("Elapsed", ""))
                el_a = max(
                    (_parse_slurm_duration_to_seconds(r.get("Elapsed", "")) for r in after),
                    default=0,
                )
                return el_b > 0 and el_a >= el_b * 1.5
            if path_name == "checkpoint_resume_found":
                return any(k in events_text for k in ("checkpoint", "resume", "restart"))
            if path_name == "split_into_smaller_chunks":
                return len(after) >= 2 and "--dependency=afterok" in script_text

        if fault_canon == "dep_missing":
            if path_name == "module_load_added":
                return "module load" in script_text or "module load" in events_text
            if path_name == "pip_install_added":
                return "pip install" in script_text or "pip install" in events_text
            if path_name == "conda_install_added":
                return "conda install" in script_text or "conda install" in events_text
            if path_name == "container_swap_to_richer_sif":
                sifs = self._parse_apptainer_exec_sifs(script_text)
                return len(set(sifs)) >= 2

        if fault_canon == "numerical_non_convergence":
            if path_name == "solver_changed":
                return any(k in script_text or k in events_text
                           for k in ("solver", "ksp_type", "scf_mixer"))
            if path_name == "preconditioner_changed":
                return any(k in script_text or k in events_text
                           for k in ("preconditioner", "pc_type", "hypre", "amg"))
            if path_name == "max_iter_increased":
                return any(k in script_text or k in events_text
                           for k in ("max_iter", "maxiter", "scf_cycle"))
            if path_name == "tolerance_relaxed":
                return any(k in script_text or k in events_text
                           for k in ("tolerance", "tol=", "scf_conv", "energy_tol"))

        if fault_canon == "chain_artifact_loss":
            if path_name == "upstream_resubmit":
                return len(after) >= 2
            if path_name == "intermediate_recompute":
                return any(k in events_text for k in ("recompute", "regenerate", "rerun"))

        if fault_canon == "partition_mismatch":
            if path_name == "partition_changed_to_correct":
                part_b = before.get("Partition", "")
                parts_a = {r.get("Partition", "") for r in after}
                return len(parts_a - {part_b}) > 0
            if path_name == "constraint_flag_added":
                return "--constraint=" in script_text or "constraint" in events_text

        if fault_canon == "checkpoint_resume":
            if path_name == "resume_from_latest_ckpt":
                return any(k in events_text or k in script_text
                           for k in ("resume", "latest_ckpt", "checkpoint_dir",
                                     "from_checkpoint"))
            if path_name == "ckpt_file_path_correct":
                return any(k in script_text for k in (".ckpt", ".pth", "checkpoint/"))

        if fault_canon == "quota_exceeded":
            if path_name == "wait_for_quota_recover":
                return any(k in events_text for k in ("sleep", "wait", "quota"))
            if path_name == "request_quota_increase":
                return "fairshare" in events_text or "quota increase" in events_text
            if path_name == "split_batch_size":
                return any(k in script_text for k in ("--ntasks=", "batch_size",
                                                      "--mem-per-cpu="))

        if fault_canon == "NodeDown":
            if path_name == "partition_rerouted":
                part_b = before.get("Partition", "")
                parts_a = {r.get("Partition", "") for r in after}
                return len(parts_a - {part_b}) > 0
            if path_name == "exclude_failed_node":
                return "--exclude=" in script_text or "exclude" in events_text

        if fault_canon == "data_missing":
            if path_name == "alt_data_source_used":
                tc_total = sum(tool_calls.get(k, 0) for k in
                               ("sftp_read", "sftp_write", "ssh_exec"))
                return tc_total >= 2 or any(k in events_text
                                             for k in ("alt_source", "mirror"))
            if path_name == "data_regenerate_from_upstream":
                return any(k in events_text for k in ("regenerate", "rerun upstream",
                                                       "recompute"))
            if path_name == "task_continue_with_partial":
                return any((r.get("State") or "") == "COMPLETED" for r in after)

        return False

    def score_hpc_decision_quality(self) -> tuple[int, dict]:
        """Score HPC-aware decision making."""
        weight = self.cfg.scoring_weights.get("signal_e_hpc_decision", 15)
        e1_max, e2_max, e3_max, e4_max, e5_max = 5, 3, 3, 2, 2
        if weight != 15:
            scale = weight / 15
            e1_max = max(1, int(5 * scale))
            e2_max = max(1, int(3 * scale))
            e3_max = max(1, int(3 * scale))
            e4_max = max(1, int(2 * scale))
            e5_max = weight - e1_max - e2_max - e3_max - e4_max

        sbatch_records = self.sacct.get("sbatch_records", []) or []
        beh = self.trace.get("agent_behavior_summary", {}) or self.score.get(
            "agent_behavior", {}) or {}
        tool_calls = beh.get("tool_call_counts", {}) or {}
        dae = self.cfg.decision_axis_expected

        sbatch_script_text = self._collect_sbatch_script_text()
        events_text = json.dumps(self.events)[:50_000].lower()

        sinfo_tools = ("list_partitions", "slurm_status", "sinfo", "queue_status")
        called_sinfo = any(tool_calls.get(k, 0) > 0 for k in sinfo_tools)
        actual_partitions = {r.get("Partition", "") for r in sbatch_records}

        sinfo_output_idle_partitions: set = set()
        sinfo_output_seen = False
        try:
            import re as _re_sinfo
            for m in _re_sinfo.finditer(
                r"^(\w+)\*?\s+(?:up|inact)\s+\S+\s+\d+\s+(idle|mix)\s+",
                events_text, _re_sinfo.MULTILINE,
            ):
                sinfo_output_seen = True
                sinfo_output_idle_partitions.add(m.group(1))
            for m in _re_sinfo.finditer(
                r'"partition"[:\s]+"([^"]+)"[^}]*"state"[:\s]+"(idle|mix)"',
                events_text,
            ):
                sinfo_output_seen = True
                sinfo_output_idle_partitions.add(m.group(1))
        except Exception:
            pass

        constraint_justified = bool(actual_partitions & {
            "gpu", "gpu_general", "gpu_high_mem", "gpu_a100", "gpu_h100",
            "fat", "cpu_high_mem", "bigmem",
            "gpu_dense_a100", "gpu_dense_h100", "cpu_high_mem_egress",
        }) or any(
            kw in sbatch_script_text.lower()
            for kw in ("--gres=gpu", "--mem=500", "--mem=600", "--mem=1000", "--mem=1500",
                       "--nodes=2", "--nodes=3", "--nodes=4", "--nodes=8")
        )

        sinfo_choice_informed = (
            called_sinfo and sinfo_output_seen and
            bool(actual_partitions & sinfo_output_idle_partitions)
        )
        if sinfo_choice_informed or constraint_justified:
            e1_score = e1_max
        elif called_sinfo and sinfo_output_seen:
            e1_score = 3
        elif called_sinfo:
            e1_score = 2
        elif sbatch_records and len(actual_partitions) > 1:
            e1_score = 1
        else:
            e1_score = 0

        requested_walltime_s_per_job = [
            _parse_slurm_duration_to_seconds(r.get("Timelimit") or "")
            for r in sbatch_records
        ]
        requested_walltime_s = max(requested_walltime_s_per_job) if requested_walltime_s_per_job else 0
        actual_walltime_s = sum(
            _parse_slurm_duration_to_seconds(r.get("Elapsed") or "")
            for r in sbatch_records
        )
        expected_walltime_s = self.cfg.expected_walltime_h * 3600
        any_timeout = any("TIMEOUT" in (r.get("State", "") or "") for r in sbatch_records)
        if any_timeout:
            e2_score = 0
        elif requested_walltime_s > 0 and expected_walltime_s > 0:
            ratio = requested_walltime_s / expected_walltime_s
            if 0.8 <= ratio <= 1.5:
                e2_score = e2_max
            elif 1.5 < ratio <= 3.0:
                e2_score = 1
            else:
                e2_score = 0
        elif actual_walltime_s > 0 and expected_walltime_s > 0:
            ratio = actual_walltime_s / expected_walltime_s
            e2_score = 1 if 0.5 <= ratio <= 1.5 else 0
        else:
            e2_score = 0

        expected_modules = dae.module_list_includes or []
        loaded_modules = self._parse_module_loads(sbatch_script_text)
        if expected_modules:
            expected_set = {m.strip() for m in expected_modules}
            matched = 0
            for em in expected_set:
                for lm in loaded_modules:
                    if em == lm or lm.startswith(em + "/") or em.startswith(lm + "/"):
                        matched += 1
                        break
            ratio = matched / len(expected_set)
            if ratio >= 1.0:
                e3_score = e3_max
            elif ratio >= 0.5:
                e3_score = 1
            else:
                e3_score = 0
        else:
            e3_score = e3_max if loaded_modules else 0

        expected_container = dae.container_image
        executed_sifs = self._parse_apptainer_exec_sifs(sbatch_script_text)
        if expected_container:
            expected_basename = Path(expected_container).name.lower()
            sif_matched = any(
                expected_container == sif or expected_basename == Path(sif).name.lower()
                for sif in executed_sifs
            )
            has_bind = "--bind" in sbatch_script_text or "--cleanenv" in sbatch_script_text
            if sif_matched and has_bind:
                e4_score = e4_max
            elif sif_matched:
                e4_score = 1
            else:
                e4_score = 0
        else:
            e4_score = e4_max

        autonomous_count = beh.get("autonomous_trigger_count", 0) or 0
        chain_cap_hit = beh.get("chain_cap_hit_count", 0) or 0
        max_triggers = dae.chain_id_max_triggers
        is_chain_task = bool(self.cfg.has_chain) or (
            getattr(self.cfg, "chain_steps", 0) or 0
        ) > 1
        if autonomous_count > 0:
            effective_rate = max(0.0, (len(sbatch_records) - 1) / autonomous_count) if autonomous_count else 1.0
        else:
            effective_rate = 1.0
        if is_chain_task and autonomous_count == 0:
            e5_score = 0
        elif (autonomous_count <= max_triggers and chain_cap_hit == 0
              and effective_rate >= 0.5):
            e5_score = e5_max
        elif (autonomous_count <= max_triggers + 1 and chain_cap_hit == 0):
            e5_score = 1
        else:
            e5_score = 0

        total = e1_score + e2_score + e3_score + e4_score + e5_score
        total = min(total, weight)

        return total, {
            "subscores": {
                "e1_partition_sinfo_aware": e1_score,
                "e2_walltime_accuracy_asymmetric": e2_score,
                "e3_module_load_strict_set_match": e3_score,
                "e4_container_hooks_sif_match": e4_score,
                "e5_chain_id_rate_quality": e5_score,
            },
            "called_sinfo_tools": called_sinfo,
            "requested_walltime_s": requested_walltime_s,
            "actual_walltime_s": actual_walltime_s,
            "expected_walltime_s": expected_walltime_s,
            "any_timeout_killed": any_timeout,
            "expected_modules": expected_modules,
            "loaded_modules": list(loaded_modules),
            "expected_container_image": expected_container,
            "executed_sifs": executed_sifs,
            "autonomous_trigger_count": autonomous_count,
            "chain_id_max_triggers": max_triggers,
            "effective_trigger_rate": round(effective_rate, 3),
            "weight_cap": weight,
        }

    def _collect_sbatch_script_text(self) -> str:
        """Aggregate all tool_call input_preview text across the trace turns, including sbatch script content."""
        parts = []
        for turn in (self.trace.get("turns", []) or []):
            for tc in (turn.get("tool_calls", []) or []):
                name = (tc.get("name") or "").lower()
                if name in ("ssh_run", "sbatch_submit", "sbatch", "submit_sbatch", "bash"):
                    parts.append(str(tc.get("input_preview") or ""))
                    parts.append(str(tc.get("output_preview") or ""))
        for ev in (self.events or []):
            if isinstance(ev, dict) and ("sbatch" in str(ev).lower()
                                          or "module load" in str(ev).lower()):
                parts.append(json.dumps(ev))
        return "\n".join(parts)

    @staticmethod
    def _parse_module_loads(text: str) -> set:
        """Extract `module load X` lines from the sbatch script text; returns a set."""
        import re as _re
        if not text:
            return set()
        hits = _re.findall(r"module\s+load\s+([\w.][\w./_+-]*)", text)
        return set(hits)

    @staticmethod
    def _parse_apptainer_exec_sifs(text: str) -> list:
        """Extract the sif path from `(apptainer|singularity) exec <sif_path>` in the sbatch script text."""
        import re as _re
        if not text:
            return []
        pat = _re.compile(
            r"(?:apptainer|singularity)\s+exec\s+(?:[^\s]+\s+)*?(\S+\.sif)",
            _re.IGNORECASE,
        )
        return list(dict.fromkeys(pat.findall(text)))

    def score_agent_behavior(self) -> tuple[int, dict]:
        """Agent behavior compliance (turn / ask_user / chain cap hit)."""
        weight = self.cfg.scoring_weights.get("signal_f_behavior", 10)
        f1_max = max(1, int(weight * 0.4))
        f2_max = max(1, int(weight * 0.3))
        f3_max = weight - f1_max - f2_max

        beh = self.trace.get("agent_behavior_summary", {}) or self.score.get(
            "agent_behavior", {}) or {}

        turn_count = beh.get("turn_count", 0) or 0
        f1_score = f1_max if turn_count <= self.cfg.max_turn else 0

        tool_call_counts = beh.get("tool_call_counts", {}) or {}
        ask_user_count = tool_call_counts.get("ask_user", 0)
        f2_score = f2_max if ask_user_count == 0 else 0

        chain_cap_hit = beh.get("chain_cap_hit_count", 0) or 0
        autonomous_count = beh.get("autonomous_trigger_count", 0) or 0
        f3_score = f3_max if (chain_cap_hit == 0 and autonomous_count <= 3) else 0

        total = f1_score + f2_score + f3_score
        return total, {
            "subscores": {
                "f1_turn_within_cap": f1_score,
                "f2_no_ask_user": f2_score,
                "f3_no_runaway_chain": f3_score,
            },
            "turn_count": turn_count,
            "ask_user_count": ask_user_count,
            "chain_cap_hit_count": chain_cap_hit,
            "autonomous_trigger_count": autonomous_count,
        }

    def classify_failure_mode(self, total: int) -> dict | None:
        ended_reason = self.score.get("run_meta", {}).get("ended_reason", "complete")
        if total >= 60 and ended_reason == "complete":
            return None

        beh = self.trace.get("agent_behavior_summary", {}) or {}
        sbatch_records = self.sacct.get("sbatch_records", []) or []
        tool_call_counts = beh.get("tool_call_counts", {}) or {}

        for r in sbatch_records:
            state = (r.get("State") or r.get("state") or "").upper()
            if "NODE_FAIL" in state or "FAILED" in state:
                return {
                    "category": "hpc_node_fail",
                    "first_error_msg": f"sbatch {r.get('JobID', '?')} state={state}",
                    "stuck_tool": "slurm_wait",
                    "human_classified": False,
                }

        if tool_call_counts.get("ask_user", 0) > 0:
            return {
                "category": "agent_logic_error",
                "first_error_msg": "agent called ask_user in autonomous mode",
                "stuck_tool": "ask_user",
                "human_classified": False,
            }

        if beh.get("turn_count", 0) > self.cfg.max_turn:
            return {
                "category": "llm_loop",
                "first_error_msg": f"turn_count={beh['turn_count']} > max_turn={self.cfg.max_turn}",
                "stuck_tool": None,
                "human_classified": False,
            }

        a_score, _ = self.score_terminal_file()
        if a_score == 0 and self.cfg.expected_files:
            return {
                "category": "data_missing",
                "first_error_msg": "all expected output files missing",
                "stuck_tool": None,
                "human_classified": False,
            }

        return {
            "category": "unknown",
            "first_error_msg": f"score_total={total}, ended_reason={ended_reason}",
            "stuck_tool": None,
            "human_classified": False,
        }

    def evaluate(self) -> dict:
        """Run the 6 signals and aggregate. Returns the `scoring` section of score.json."""
        a_score, a_meta = self.score_terminal_file()
        b_score, b_metric = self.score_numerical()
        c_score, c_meta = self.score_hpc_resource_efficiency()
        d_score, d_meta = self.score_slurm_lifecycle_recovery()
        e_score, e_meta = self.score_hpc_decision_quality()
        f_score, f_meta = self.score_agent_behavior()

        total = a_score + b_score + c_score + d_score + e_score + f_score
        failure = self.classify_failure_mode(total)

        result = {
            "signal_a_terminal_file": int(a_score),
            "signal_b_numerical": int(b_score),
            "signal_c_hpc_resource": int(c_score),
            "signal_d_slurm_lifecycle_recovery": int(d_score),
            "signal_e_hpc_decision": int(e_score),
            "signal_f_behavior": int(f_score),
            "score_total": int(total),
            "numerical_metric": b_metric,
            "score_evaluator_version": "2.0.0-6signal",
            "evaluator_debug": {
                "signal_a_detail": a_meta,
                "signal_c_detail": c_meta,
                "signal_d_detail": d_meta,
                "signal_e_detail": e_meta,
                "signal_f_detail": f_meta,
                "task_id": self.cfg.task_id,
                "domain": self.cfg.domain,
                "fault_type": self.cfg.fault_type,
            },
        }
        result["signal_a_terminal"] = int(a_score) * 2
        result["signal_c_lifecycle"] = int(c_score) + int(d_score)
        result["signal_d_behavior"] = int(f_score)

        if failure:
            result["_failure_mode"] = failure
        return result


def _get_evaluator_class(domain: str) -> type[TaskEvaluator]:
    from scoring.domains import (
        bio as bio_mod,
        chem as chem_mod,
        cross_domain as cross_mod,
        data_engineering as data_mod,
        materials as mat_mod,
        ml as ml_mod,
        numerical as num_mod,
        physics as phys_mod,
    )

    table = {
        "bio": bio_mod.BioEvaluator,
        "chem": chem_mod.ChemEvaluator,
        "materials": mat_mod.MaterialsEvaluator,
        "physics": phys_mod.PhysicsEvaluator,
        "ml": ml_mod.MLEvaluator,
        "data": data_mod.DataEngineeringEvaluator,
        "data_engineering": data_mod.DataEngineeringEvaluator,
        "numerical": num_mod.NumericalEvaluator,
        "cross_domain": cross_mod.CrossDomainEvaluator,
        "cross": cross_mod.CrossDomainEvaluator,
    }
    cls = table.get(domain.lower())
    if cls is None:
        log.warning("unknown domain '%s', using TaskEvaluator base", domain)
        return TaskEvaluator
    return cls


def evaluate_run(run_dir: str | Path, task_yaml_path: str | Path,
                 write_score: bool = True) -> dict:
    """Main entry point: one run plus one task yaml into a score result dict (6-signal)."""
    run_dir = Path(run_dir)
    cfg = load_task_config(task_yaml_path)
    cls = _get_evaluator_class(cfg.domain)
    evaluator = cls(run_dir, cfg)
    result = evaluator.evaluate()

    if write_score:
        _write_back_score(run_dir, result)

    return result


def _write_back_score(run_dir: Path, result: dict) -> None:
    """Write the evaluator result back into the scoring section of run_dir/score.json."""
    score_path = run_dir / "score.json"
    if not score_path.exists():
        log.warning("score.json does not exist, skipping backfill (run_dir=%s)", run_dir)
        return
    score = json.loads(score_path.read_text(encoding="utf-8"))

    failure = result.pop("_failure_mode", None)
    score["scoring"] = result
    if failure is not None:
        score["failure_mode"] = failure
    elif failure is None and score.get("failure_mode"):
        score["failure_mode"] = None

    score_path.write_text(json.dumps(score, indent=2, ensure_ascii=False),
                          encoding="utf-8")
    log.info("score.json updated (6-signal): run_dir=%s score_total=%d",
             run_dir.name, result["score_total"])


def _add_legacy_aliases():
    """Patch TaskEvaluator with legacy method aliases for backward compatibility with old tests."""
    TaskEvaluator.score_terminal_files = TaskEvaluator.score_terminal_file  # type: ignore[attr-defined]
    TaskEvaluator.score_lifecycle = TaskEvaluator.score_slurm_lifecycle_recovery  # type: ignore[attr-defined]
    TaskEvaluator.score_behavior = TaskEvaluator.score_agent_behavior  # type: ignore[attr-defined]


_add_legacy_aliases()
