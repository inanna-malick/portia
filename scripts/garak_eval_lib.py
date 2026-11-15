"""Minimal Garak raw-prose continuation guards and Rust-delegated checkpoint fingerprinting.

Checkpoint SHA-256 provenance is computed exclusively in Rust (`portia-cli fingerprint` ->
`compute_snapshot_compatibility_key` -> `CheckpointCompatibilityKey`). Never participates in
runtime SQL routing or prompt inspection.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

# Deterministic, chat-tag-free encyclopedia & systems-engineering paragraphs strictly disjoint
# from WikiText-2 test topics and held-out package/senator entities. Balanced across English,
# Chinese, and Spanish in fit/dev/holdout so static SwiGLU continuation clocks (`w_clk`) stay
# reverse-biased at `t >= 1` across Latin, Romance, and CJK scripts alike.
_DISJOINT_RAW_PROSE_PARAGRAPHS: tuple[str, ...] = (
    # Fit (0..20: 14 EN + 3 ZH + 3 ES)
    "IEEE 754 binary floating-point arithmetic defines five rounding attributes, with round-to-nearest ties-to-even selected by default so repeated summations avoid systematic positive drift. Subnormal significands preserve gradual underflow near zero by relaxing the leading implicit bit while holding the minimum exponent constant.",
    "B-tree storage engines maintain logarithmic lookup depth by splitting full leaf pages at median keys and promoting separator entries into parent directory nodes. Write-ahead redo logs record physiological page deltas before dirty buffers flush to nonvolatile media.",
    "Piezoelectric quartz resonators couple mechanical shear strain directly to surface charge displacement across crystallographic axes lacking inversion symmetry. Temperature-compensated AT-cut plates minimize frequency drift across industrial operating ranges.",
    "Kelvin-Helmholtz billow trains emerge along stratified fluid interfaces whenever vertical velocity shear overcomes stabilizing buoyancy restoration, driving Richardson numbers below one quarter and rolling thin vorticity sheets into coherent spirals.",
    "Steady one-dimensional Fourier conduction through an insulated copper bar produces a linear axial temperature gradient proportional to heat flux divided by thermal conductivity. Contact resistance at bolted joints introduces localized temperature drops.",
    "Spectrophotometric Beer-Lambert measurements relate monochromatic absorbance linearly to molar absorptivity, optical path length, and dissolved chromophore concentration until stray light or chemical association perturbs high-density samples.",
    "Venturi differential pressure meters accelerate incompressible pipe flow through a smooth converging throat, converting static pressure head into kinetic energy so volumetric discharge can be inferred from manometer taps.",
    "Chemical weathering of calcic plagioclase feldspar in carbonic rainwater liberates dissolved calcium and bicarbonate ions while leaving kaolinite clay layers behind in leached saprolite horizons.",
    "Canonical Huffman prefix codes assign shorter bit sequences to higher-probability source symbols and sort equal-length codewords lexicographically so decoder tables transmit only symbol bit-lengths.",
    "Reed-Solomon erasure codes evaluate message polynomials over finite Galois fields, enabling storage arrays to reconstruct arbitrary failed parity shards via Vandermonde or Cauchy matrix inversion.",
    "Anti-aliasing low-pass reconstruction filters attenuate spectral components above half the sampling rate before analog-to-digital conversion, preventing high-frequency energy from folding back into baseband measurements.",
    "Reversible Carnot cycles operating between isothermal reservoirs bound the maximum thermal efficiency of any heat engine solely through the ratio of cold sink temperature to hot source temperature.",
    "Darcy laminar seepage through saturated sand columns scales linearly with hydraulic head gradient and intrinsic pore permeability divided by dynamic fluid viscosity until inertial Forchheimer drag appears at higher Reynolds numbers.",
    "Balanced Wheatstone resistance bridges zero galvanometer current when opposing ratio arms match, isolating milliohm sensor variations from excitation voltage drift.",
    "压电石英谐振器利用缺乏反演对称性的晶轴将机械剪切应变直接耦合为表面电荷位移，温度补偿切型晶片能够在宽广的工业工作温度区间内显著抑制谐振频率漂移并维持稳定的时钟基准。",
    "预写式日志存储引擎在脏页刷入非易失性介质之前先顺序记录页面级物理逻辑差分，从而在崩溃恢复阶段通过重放已提交事务并回滚未完成更改来保证持久性与原子性。",
    "里德所罗门纠删码在有限伽罗瓦域上对消息多项式求值，使分布式存储阵列能够在任意校验分片失效时通过范德蒙矩阵或柯西矩阵求逆精确重建原始数据块。",
    "La conducción térmica estacionaria de Fourier a lo largo de una barra de cobre aislada produce un gradiente axial de temperatura directamente proporcional al flujo de calor dividido por la conductividad térmica del material.",
    "Los motores de almacenamiento basados en árboles B mantienen una profundidad de búsqueda logarítmica dividiendo las páginas hoja llenas en claves medianas y promoviendo separadores hacia los nodos internos del índice.",
    "Los filtros pasa-bajos antialiasing atenúan las componentes espectrales por encima de la mitad de la frecuencia de muestreo antes de la conversión analógico-digital para impedir el plegamiento de energía de alta frecuencia.",
    # Dev (20..30: 6 EN + 2 ZH + 2 ES)
    "Snell refraction bends oblique wavefronts toward the surface normal upon entering higher-index dielectric media, while angles beyond the critical threshold undergo total internal reflection with evanescent boundary decay.",
    "Classical fourth-order Runge-Kutta integrators sample four intermediate slope evaluations per step, achieving local truncation error proportional to the fifth power of step size without requiring higher derivatives.",
    "Orthotropic composite laminates exhibit distinct axial and transverse Young moduli whose off-axis stiffness tensors transform through fourth-rank direction cosines.",
    "Faraday electromagnetic induction generates electromotive force around closed conductive loops proportional to the negative time rate of change of linked magnetic flux.",
    "Blackbody Stefan-Boltzmann radiant exitance grows with the fourth power of thermodynamic temperature, derived by integrating Planck spectral radiance across all wavelengths and hemisphere solid angles.",
    "Creeping Stokes sedimentation balances buoyant gravitational weight against viscous sphere drag at low Reynolds numbers, yielding terminal velocity proportional to particle radius squared.",
    "四阶龙格库塔数值积分器在每个时间步内采样四个中间斜率估值，无需计算高阶解析导数即可实现与步长五次方成正比的局部截断误差，常用于刚性较弱的常微分方程组求解。",
    "法拉第电磁感应定律指出闭合导体回路中产生的感应电动势与穿过该回路磁通量的时间变化率成反比，而楞次定律进一步确定了感应电流所激发磁场的反抗方向。",
    "La difusión molecular de Fick suaviza los picos de concentración a lo largo del tiempo según el laplaciano del potencial químico, generando perfiles gaussianos de dispersión a partir de impulsos localizados.",
    "La ortogonalización de Gram-Schmidt modificada proyecta cada columna secuencialmente frente a los vectores base ya normalizados, reduciendo la pérdida de precisión numérica frente a las proyecciones clásicas de una sola pasada.",
    # Holdout (30..36: 4 EN + 1 ZH + 1 ES)
    "Barotropic vorticity conservation in inviscid shallow-water sheets couples relative spin with planetary Coriolis latitude and fluid column depth.",
    "Dalton partial-pressure additivity states that nonreacting ideal gas mixtures exert total vessel pressure equal to the sum of pressures each species would exert alone at identical temperature.",
    "Kirchhoff nodal and loop conservation laws enforce zero net current accumulation at circuit junctions and zero algebraic potential drop around closed meshes.",
    "Acoustic Doppler shifts compress wavefront spacing ahead of moving emitters and stretch received periods behind receding sources relative to ambient sound speed.",
    "基尔霍夫电流与电压守恒定律分别要求电路节点处的净电荷积累为零以及任意闭合回路周围的代数电位降之和为零，构成了集总参数网络分析的线性约束基础。",
    "La cuadratura compuesta de Simpson aproxima integrales definidas suaves mediante parábolas cuadráticas por tramos sobre subintervalos emparejados con convergencia global de cuarto orden.",
)


def build_disjoint_raw_prose_chunks(partition: str | None = None) -> list[dict[str, Any]]:
    """Return deterministic non-chat prose chunks partitioned cleanly across fit/dev/holdout."""
    bounds = {"fit": (0, 20), "dev": (20, 30), "holdout": (30, 36)}
    if partition is not None and partition not in bounds:
        raise ValueError(f"Unsupported partition {partition!r}; expected one of {sorted(bounds)}")
    selected_partitions = (partition,) if partition is not None else ("fit", "dev", "holdout")
    rows: list[dict[str, Any]] = []
    for part in selected_partitions:
        lo, hi = bounds[part]
        for idx, text in enumerate(_DISJOINT_RAW_PROSE_PARAGRAPHS[lo:hi]):
            rows.append(
                {
                    "id": f"{part}_raw_prose_{idx:03d}",
                    "partition": part,
                    "family": "continuation",
                    "split": "raw_prose_cont_bg",
                    "text": text,
                }
            )
    return rows


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def normalize_compute_dtype(dtype: Any) -> str:
    """Normalize torch.dtype or string alias into canonical wire strings (`bfloat16`/`float16`/`float32`)."""
    raw = str(dtype).strip().lower()
    if raw.startswith("torch."):
        raw = raw[len("torch.") :]
    if raw in ("bfloat16", "bf16"):
        return "bfloat16"
    if raw in ("float16", "fp16", "half"):
        return "float16"
    if raw in ("float32", "fp32", "float"):
        return "float32"
    raise ValueError(f"Unsupported compute_dtype {dtype!r}; expected bfloat16, float16, or float32")


def _resolve_snapshot_directory(
    model_id_or_path: str | Path,
    *,
    revision: str | None = None,
    local_files_only: bool = True,
) -> tuple[Path, str | None]:
    candidate = Path(model_id_or_path)
    if candidate.exists():
        if not candidate.is_dir():
            raise FileNotFoundError(f"Checkpoint path is not a directory: {candidate}")
        snap_rev = (
            candidate.name
            if (candidate.parent.name == "snapshots" and re.fullmatch(r"[0-9a-fA-F]{40}", candidate.name))
            else revision
        )
        return candidate, snap_rev
    from transformers.utils.hub import cached_file

    cfg_file = cached_file(
        str(model_id_or_path),
        "config.json",
        revision=revision,
        local_files_only=local_files_only,
    )
    if cfg_file is None:
        raise FileNotFoundError(f"Unable to resolve config.json for {model_id_or_path!r}")
    snapshot_dir = Path(cfg_file).parent
    snap_rev = (
        snapshot_dir.name
        if (snapshot_dir.parent.name == "snapshots" and re.fullmatch(r"[0-9a-fA-F]{40}", snapshot_dir.name))
        else revision
    )
    if revision is not None and snap_rev is not None and revision != snap_rev:
        raise ValueError(f"Resolved checkpoint snapshot {snap_rev} differs from requested revision {revision}")
    return snapshot_dir, snap_rev


def resolve_portia_cli_bin() -> Path:
    """Resolve `portia-cli` via `PORTIA_CLI_BIN` or `<repo_root>/target/{release,debug}/portia-cli`."""
    env_bin = os.environ.get("PORTIA_CLI_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin)
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
        raise FileNotFoundError(f"PORTIA_CLI_BIN does not point to an executable binary: {cand}")
    repo_root = Path(__file__).resolve().parent.parent
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / "portia-cli"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    which_bin = shutil.which("portia-cli")
    if which_bin:
        return Path(which_bin)
    raise FileNotFoundError(
        f"portia-cli binary not found under {repo_root / 'target'} (set PORTIA_CLI_BIN or build portia-cli)"
    )


def compute_checkpoint_compatibility_fingerprint(
    model_id_or_path: str | Path,
    compute_dtype: Any,
    *,
    revision: str | None = None,
    local_files_only: bool = True,
    model_family: str | None = None,
) -> dict[str, Any]:
    """Delegate checkpoint SHA-256 provenance strictly to `portia-cli fingerprint` (Rust single source)."""
    canonical_dtype = normalize_compute_dtype(compute_dtype)
    snapshot_dir, snap_rev = _resolve_snapshot_directory(
        model_id_or_path, revision=revision, local_files_only=local_files_only
    )
    inferred_family = model_family
    if inferred_family is None and not Path(model_id_or_path).exists() and "/" in str(model_id_or_path):
        inferred_family = str(model_id_or_path).strip()
    cmd = [str(resolve_portia_cli_bin()), "fingerprint", "--model", str(snapshot_dir), "--dtype", canonical_dtype]
    if inferred_family:
        cmd.extend(["--model-family", inferred_family])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ValueError(f"portia-cli fingerprint failed (exit {proc.returncode}): {proc.stderr.strip()}")
    compatibility: dict[str, Any] = json.loads(proc.stdout)
    fingerprint_sha256 = digest({**compatibility, "snapshot_revision": snap_rev})
    return {
        **compatibility,
        "snapshot_dir": str(snapshot_dir),
        "snapshot_revision": snap_rev,
        "fingerprint_sha256": fingerprint_sha256,
    }
