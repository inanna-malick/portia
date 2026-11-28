"""Zero-leakage Generic-QA background corpus and document-grouped cross-validated
Ledoit-Wolf shrinkage whitener (`lambda*`) for small-sample / cross-family CGS2 deflation.

Eliminates the `N << d_model` narrow-template covariance collapse where fitting `(mu_bg, Sigma_bg)`
on a small task-specific slice (`fit[:32]`) absorbs one task family's lexical carrier into `mu_bg`
and leaves unseen reasoning families in the un-whitened minimal-variance tail.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch

from .cgs2 import WhitenerState, fit_ledoit_wolf

GENERIC_QA_DOMAINS_16: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "oceanography",
        (
            (
                "Why does cold polar seawater sink beneath warmer subtropical surface currents?",
                "Brine rejection during sea-ice formation raises salinity while subzero air cools the surface layer, increasing water density enough to drive deep thermohaline convection.",
            ),
            (
                "How do abyssal ocean trenches form along convergent plate margins?",
                "Dense oceanic lithosphere bends downward and subducts beneath an overriding plate, carving a steep bathymetric trough along the plate boundary.",
            ),
            (
                "What causes semidiurnal coastal tides to occur roughly twice each lunar day?",
                "Gravitational pull from the Moon and centrifugal balance in the Earth-Moon system create two opposite tidal bulges as Earth rotates.",
            ),
            (
                "How do pelagic upwelling zones sustain dense marine food webs?",
                "Alongshore winds push surface water seaward through Ekman transport, drawing cold nitrate-rich and phosphate-rich deep water into the sunlit euphotic zone.",
            ),
        ),
    ),
    (
        "metallurgy",
        (
            (
                "Why do blacksmiths temper quenched high-carbon steel at moderate heat?",
                "Rapid quenching traps brittle martensite crystals, and reheating to a controlled temperature relieves internal stress while precipitating fine carbides for toughness.",
            ),
            (
                "How does adding tin to molten copper alter the resulting bronze alloy?",
                "Tin atoms substitute into the copper lattice and impede dislocation slip, lowering the casting melting point while substantially increasing hardness.",
            ),
            (
                "What prevents thin surface oxide films on aluminum from flaking away?",
                "Aluminum reacts instantaneously with oxygen to form a dense, adherent corundum layer that seals the underlying metal against further corrosion.",
            ),
            (
                "Why is limestone flux charged into an ironmaking blast furnace?",
                "Calcium oxide from calcined limestone combines with silica impurities in the ore to form liquid calcium silicate slag that floats above molten iron.",
            ),
        ),
    ),
    (
        "optics",
        (
            (
                "Why does a triangular flint-glass prism separate white sunlight into a spectrum?",
                "Refractive index increases toward shorter wavelengths in dispersive glass, bending violet rays through a steeper angle than red rays at both interfaces.",
            ),
            (
                "How do anti-reflective lens coatings suppress surface glare?",
                "A quarter-wavelength dielectric film produces a half-cycle phase shift between front and back reflections so the two reflected waves interfere destructively.",
            ),
            (
                "What limits the angular resolution of an aberration-free circular telescope aperture?",
                "Diffraction across a finite aperture spreads each point source into an Airy pattern whose first dark ring scales with wavelength divided by aperture diameter.",
            ),
            (
                "How does an optical fiber confine light signals around gentle bends?",
                "A higher-index silica core surrounded by lower-index cladding reflects rays above the critical angle through total internal reflection.",
            ),
        ),
    ),
    (
        "botany",
        (
            (
                "How do tall conifers lift water from roots to upper needles without mechanical pumps?",
                "Transpiration from leaf stomata generates negative capillary tension that pulls cohesive water columns upward through lignified xylem tracheids.",
            ),
            (
                "Why do desert succulents open their stomatal pores primarily at night?",
                "Crassulacean acid metabolism fixes carbon dioxide into malic acid in cool night air so stomata remain sealed during hot daytime sunshine.",
            ),
            (
                "What triggers deciduous broadleaf trees to form corky abscission layers in autumn?",
                "Shortening photoperiods and cooler nights reduce auxin transport from leaf blades, activating enzymatic cell separation at the petiole base.",
            ),
            (
                "How do leguminous root nodules enrich nitrogen-poor agricultural soils?",
                "Symbiotic rhizobia bacteria housed inside oxygen-buffered root nodules reduce atmospheric dinitrogen gas into plant-available ammonium.",
            ),
        ),
    ),
    (
        "glaciology",
        (
            (
                "How does loose alpine snowfall transform into dense blue glacial ice?",
                "Overburden pressure from successive winter accumulation sinters snow grains into granular firn and eventually seals trapped air bubbles into crystalline ice.",
            ),
            (
                "What carves U-shaped glacial troughs out of V-shaped river valleys?",
                "Thick valley glaciers abrade bedrock with entrained boulders and pluck fractured blocks along both valley walls as ice flows downslope.",
            ),
            (
                "Why do terminal moraines accumulate as arcuate ridges across valley floors?",
                "Rock debris carried forward by flowing ice piles up along the stationary snout where melting balances downward glacial transport.",
            ),
            (
                "How do ice-core gas bubbles record ancient atmospheric composition?",
                "Once firn compacts past pore close-off depth, tiny pockets of contemporaneous air remain hermetically trapped inside the surrounding ice matrix.",
            ),
        ),
    ),
    (
        "acoustics",
        (
            (
                "Why does lowering the tension on a cello string drop its fundamental pitch?",
                "Transverse wave speed scales with the square root of tension divided by linear mass density, reducing the standing-wave oscillation frequency.",
            ),
            (
                "How do porous mineral-wool panels reduce reverberation inside recording studios?",
                "Oscillating air molecules experience viscous friction inside interconnected fiber pores, converting acoustic kinetic energy into trace heat.",
            ),
            (
                "Why does a siren sound higher in pitch while approaching a stationary listener?",
                "Source motion toward the observer compresses successive acoustic wavefronts into a shorter apparent wavelength and higher arrival frequency.",
            ),
            (
                "What gives a clarinet a hollow timbre dominated by odd harmonics?",
                "A cylindrical bore acting with a reed behaves acoustically like a pipe closed at one end, supporting standing waves at odd multiples of the fundamental.",
            ),
        ),
    ),
    (
        "cartography",
        (
            (
                "Why can no flat map projection preserve both true areas and true angles everywhere?",
                "A sphere has positive Gaussian curvature while a plane has zero Gaussian curvature, so Gauss's theorem forbids isometric flattening without distortion.",
            ),
            (
                "How did mariners use a marine chronometer to determine longitude at sea?",
                "Comparing local solar noon against Greenwich reference time kept by the chronometer converted each hour of offset into fifteen degrees of longitude.",
            ),
            (
                "Why do closely spaced contour lines on a topographic sheet indicate steep terrain?",
                "Each contour traces a fixed elevation increment, so a short horizontal map distance between adjacent contours reflects a rapid vertical rise.",
            ),
            (
                "What advantage did the Mercator projection offer sixteenth-century navigators?",
                "Conformal cylindrical scaling maps every constant-compass rhumb course onto a straight line segment across the chart.",
            ),
        ),
    ),
    (
        "meteorology",
        (
            (
                "Why do rising air parcels cool even without exchanging heat with surrounding air?",
                "As ambient pressure drops with altitude, the ascending parcel expands and performs work on its surroundings, lowering its internal temperature adiabatically.",
            ),
            (
                "What deflects large-scale Northern Hemisphere winds to the right of their pressure gradient?",
                "Earth's eastward rotation introduces an apparent Coriolis acceleration proportional to wind speed and the sine of latitude.",
            ),
            (
                "How do lenticular clouds remain stationary above mountain crests in strong winds?",
                "Moist air condenses continuously as it rises into the cold crest of a standing lee wave and evaporates again on the descending side.",
            ),
            (
                "Why does radiation fog form most readily on calm, cloudless nights?",
                "Unobstructed infrared cooling chills the ground and adjacent moist air below its dew point while light turbulence keeps droplets suspended near the surface.",
            ),
        ),
    ),
    (
        "ceramics",
        (
            (
                "What chemical change occurs when kaolin clay is fired past five hundred degrees Celsius?",
                "Structural hydroxyl groups leave the layered aluminosilicate lattice as water vapor, converting plastic clay irreversibly into rigid metakaolin.",
            ),
            (
                "Why do potters wedge damp stoneware clay thoroughly before throwing on a wheel?",
                "Spiral kneading expels trapped air pockets and aligns moisture gradients uniformly so vessel walls neither blister nor warp in the kiln.",
            ),
            (
                "How does craze crackling develop across a cooled ceramic glaze?",
                "When the glassy coating has a higher thermal expansion coefficient than the underlying clay body, tensile stress fractures the glaze during cooling.",
            ),
            (
                "What makes vitrified porcelain translucent when potted in thin cross-sections?",
                "High-temperature firing melts feldspar flux into a dense silica glass matrix interlocked with fine mullite needles and minimal light-scattering porosity.",
            ),
        ),
    ),
    (
        "astronomy",
        (
            (
                "Why do main-sequence stars of higher mass exhaust their core hydrogen much faster?",
                "Steeper gravitational compression raises core temperature and pressure, accelerating nuclear fusion luminosity far faster than fuel mass increases.",
            ),
            (
                "How does stellar parallax measure the distance to nearby stars?",
                "Observing a star from opposite sides of Earth's orbit reveals a tiny semi-annual angular shift against distant background galaxies.",
            ),
            (
                "What supports a white dwarf star against further gravitational collapse?",
                "Quantum Pauli exclusion among tightly packed electrons generates temperature-independent electron degeneracy pressure balancing inward gravity.",
            ),
            (
                "Why do comet dust tails curve gently away from the straight ionized gas tail?",
                "Solar radiation pressure pushes solid dust grains onto slower Keplerian orbits, whereas solar-wind magnetic fields sweep ions directly antisunward.",
            ),
        ),
    ),
    (
        "paleontology",
        (
            (
                "How does permineralization preserve cellular wood anatomy in petrified logs?",
                "Silica-rich groundwater infiltrates buried plant tissue and precipitates microcrystalline quartz inside cell lumens before organic walls decay.",
            ),
            (
                "Why are marine trilobite exoskeletons far commoner in the fossil record than jellyfish?",
                "Calcified dorsal carapaces resist scavenging and compaction during rapid seafloor burial, whereas soft gelatinous tissues decompose quickly.",
            ),
            (
                "What makes widespread ammonite species valuable as Mesozoic index fossils?",
                "Rapid evolutionary turnover combined with broad geographic dispersal allows specific suture patterns to correlate rock strata across continents.",
            ),
            (
                "How do trace fossils such as fossilized trackways differ from body fossils?",
                "Ichnofossils record behavioral impressions like burrows and footprints in sediment rather than mineralized remains of the organism itself.",
            ),
        ),
    ),
    (
        "typography",
        (
            (
                "Why did early punchcutters alloy lead with antimony and tin for movable type?",
                "Tin improves fluidity in fine matrix corners while antimony expands slightly on solidification, yielding crisp letterforms that resist press wear.",
            ),
            (
                "What visual role do optical ink traps play in small newsprint typefaces?",
                "Recessed notches at acute stroke junctions give spreading printing ink room to flow on absorbent paper without clogging counters.",
            ),
            (
                "Why are curved letters like O designed with slight overshoot past flat capitals?",
                "A rounded apex touches the cap line at only a single tangent point, so extending slightly beyond the baseline and cap height equalizes perceived height.",
            ),
            (
                "How does kerning differ from uniform letter-spacing across a word?",
                "Tracking adjusts spacing equally between all glyphs, whereas kerning tunes specific pair offsets such as A and V to balance negative space.",
            ),
        ),
    ),
    (
        "volcanology",
        (
            (
                "Why do silica-rich rhyolitic magmas erupt far more explosively than fluid basalts?",
                "Polymerized silicate networks raise magma viscosity by orders of magnitude, trapping expanding steam and carbon dioxide bubbles until violent fragmentation.",
            ),
            (
                "How do hexagonal basalt columns form inside thick cooling lava flows?",
                "Uniform thermal contraction after solidification propagates three-way tensile fracture networks inward perpendicular to the cooling surfaces.",
            ),
            (
                "What produces pillow lavas along mid-ocean ridge fissures?",
                "Cold deep-sea water chills the skin of extruded basalt into flexible glassy lobes that inflate and bud repeatedly as magma advances.",
            ),
            (
                "Why can volcanic ash plumes disrupt jet aircraft engines hundreds of kilometers downwind?",
                "Silicate glass shards melt inside hot combustion chambers and resolidify as ceramic deposits across cooler turbine stator vanes.",
            ),
        ),
    ),
    (
        "horology",
        (
            (
                "How did John Harrison's gridiron pendulum compensate for room temperature swings?",
                "Alternating brass and steel rods with different thermal expansion rates were linked in opposition so downward steel expansion was cancelled by upward brass expansion.",
            ),
            (
                "What function does the escapement serve in a mechanical watch movement?",
                "It arrests unconstrained gear-train rotation at regular intervals while delivering tiny impulse ticks that sustain the balance wheel's oscillation.",
            ),
            (
                "Why are synthetic ruby bearings used at high-friction pivots in watchmaking?",
                "Crystalline corundum offers extreme surface hardness and low friction against polished steel arbors, minimizing wear over decades of continuous running.",
            ),
            (
                "How do quartz wristwatches regulate timekeeping with battery power?",
                "An electronic oscillator drives a piezoelectric quartz tuning fork near thirty-two kilohertz, and binary counters divide that frequency down to one pulse per second.",
            ),
        ),
    ),
    (
        "mycology",
        (
            (
                "How do ectomycorrhizal fungi assist forest trees during summer dry spells?",
                "Microscopic hyphal networks extend far beyond coarse root tips to harvest soil water and phosphorus in exchange for photosynthetic sugars.",
            ),
            (
                "What launches basidiospores cleanly off the gills of gilled mushrooms?",
                "Coalescence of a tiny Buller's drop of condensed moisture at the spore base shifts center of mass abruptly, catapulting the spore into the inter-gill air gap.",
            ),
            (
                "Why do fairy rings expand outward across pasture turf year after year?",
                "Subterranean mycelium depletes readily available organic nutrients behind its advancing margin and fruits season after season along the outer growth front.",
            ),
            (
                "How do wood-decay white-rot fungi break down tough tree trunks?",
                "Extracellular peroxidase and laccase enzymes oxidize cross-linked lignin polymers, exposing cellulose fibers that brown-rot species leave behind.",
            ),
        ),
    ),
    (
        "linguistics",
        (
            (
                "What distinguishes a voiced consonant from its voiceless counterpart at the same place of articulation?",
                "Vocal folds vibrate periodically across the glottis during voiced stops and fricatives, whereas voiceless articulations allow airflow through an open glottis.",
            ),
            (
                "How do tonal languages use fundamental pitch differently from intonation-only languages?",
                "Lexical tone contrasts pitch contours on individual syllables to distinguish unrelated word meanings rather than signaling sentence-level mood alone.",
            ),
            (
                "Why do unstressed vowels in rapid speech frequently centralize toward schwa?",
                "Shorter articulatory duration leaves the tongue body insufficient time to reach peripheral high or low vowel targets before the next consonant.",
            ),
            (
                "What characterizes agglutinative morphology in languages like Turkish or Finnish?",
                "Words assemble linear chains of distinct affixes in which each morpheme typically encodes a single grammatical category such as case, number, or tense.",
            ),
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ShrinkageSelectionReport:
    """Out-of-document Group-K-Fold CV optimal Ledoit-Wolf shrinkage report."""

    optimal_shrinkage: float
    plug_in_ledoit_wolf: float
    best_cv_neg_log_likelihood: float
    plugin_cv_neg_log_likelihood: float
    num_rows: int
    num_groups: int
    d_model: int


def build_generic_qa_background_corpus(max_pairs: int = 64) -> list[tuple[str, str, str]]:
    """Return `(domain, question, answer)` triples from the 16-domain encyclopedic QA bank (`0` task overlap)."""
    if max_pairs < 1:
        raise ValueError(f"max_pairs must be >= 1, got {max_pairs}")
    flat: list[tuple[str, str, str]] = []
    # Interleave across all 16 domains so any prefix `[:k]` is uniformly domain-balanced!
    n_rounds = max(len(items) for _, items in GENERIC_QA_DOMAINS_16)
    for r in range(n_rounds):
        for dom, items in GENERIC_QA_DOMAINS_16:
            if r < len(items):
                q, a = items[r]
                flat.append((dom, q, a))
                if len(flat) >= max_pairs:
                    return flat
    return flat


def build_generic_qa_probe_texts(
    max_pairs: int = 64,
    *,
    fewshot_prefix: str = "",
    word_offsets: Sequence[int] = (0, 3, 7, 12, 17),
) -> tuple[list[str], list[int]]:
    """Build formatted `"Q: ...\\nA:..."` probe strings and document-group IDs for grouped CV shrinkage.

    Every probe string uses strictly general encyclopedic QA (`0` benchmark prompts, `0` task rollouts).
    """
    triples = build_generic_qa_background_corpus(max_pairs=max_pairs)
    texts: list[str] = []
    doc_groups: list[int] = []
    clean_offsets = sorted({max(0, int(w)) for w in word_offsets})
    if not clean_offsets:
        clean_offsets = [0]

    for doc_id, (_dom, q, a) in enumerate(triples):
        words = a.split()
        stem = f"{fewshot_prefix}Q: {q}\nA:"
        for off in clean_offsets:
            if off == 0:
                texts.append(stem)
                doc_groups.append(doc_id)
            elif off <= len(words):
                texts.append(f"{stem} {' '.join(words[:off])}")
                doc_groups.append(doc_id)
    return texts, doc_groups


def select_group_cv_shrinkage(
    x_bg: torch.Tensor,
    doc_groups: Sequence[int] | None = None,
    *,
    n_folds: int = 5,
    candidate_grid: Sequence[float] | None = None,
    eps: float = 1e-12,
) -> ShrinkageSelectionReport:
    """Select optimal isotropic shrinkage `lambda* in (0, 1]` via exact $O(r)$ thin-SVD Group-K-Fold Gaussian NLL.

    When multiple token offsets (`0, 3, 7, 12, 17`) are harvested per QA document, standard i.i.d.
    plug-in Ledoit-Wolf treats correlated intra-document states as independent samples and can
    under-shrink in `N < d_model`. Holding out whole document groups maximizes out-of-document
    Gaussian predictive log-likelihood across `d_model` dimensions without materializing `[d, d]`
    matrices inside the grid search.
    """
    if x_bg.ndim != 2 or x_bg.shape[0] < 4 or x_bg.shape[1] < 1:
        raise ValueError(f"x_bg must have shape [n >= 4, d >= 1], got {tuple(x_bg.shape)}")
    n, d = int(x_bg.shape[0]), int(x_bg.shape[1])
    x = x_bg.detach().to(dtype=torch.float64, device="cpu")

    plug_ws = fit_ledoit_wolf(x, eps=eps)
    rho_lw = float(plug_ws.shrinkage)

    if doc_groups is None:
        groups = list(range(n))
    else:
        if len(doc_groups) != n:
            raise ValueError(f"doc_groups len ({len(doc_groups)}) != x_bg rows ({n})")
        groups = [int(g) for g in doc_groups]

    unique_groups = sorted(set(groups))
    eff_folds = min(max(2, int(n_folds)), len(unique_groups))
    group_to_fold = {g: (idx % eff_folds) for idx, g in enumerate(unique_groups)}

    if candidate_grid is None:
        grid_set = {
            round(v, 6)
            for v in (
                [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.09, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30]
                + [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]
                + [max(0.01, min(1.0, rho_lw))]
            )
        }
        grid = sorted(grid_set)
    else:
        grid = sorted({max(1e-4, min(1.0, float(v))) for v in candidate_grid})

    # Precompute thin SVD per fold once: O(eff_folds * n^2 * d)
    fold_svd_cache: list[tuple[torch.Tensor, float, int, float, torch.Tensor]] = []
    for f_idx in range(eff_folds):
        tr_idx = [i for i, g in enumerate(groups) if group_to_fold[g] != f_idx]
        va_idx = [i for i, g in enumerate(groups) if group_to_fold[g] == f_idx]
        if len(tr_idx) < 2 or not va_idx:
            continue
        x_tr = x[tr_idx]
        x_va = x[va_idx]
        mu_tr = x_tr.mean(dim=0, keepdim=True)
        c_tr = (x_tr - mu_tr) / math.sqrt(len(tr_idx))
        if c_tr.shape[0] < d:
            v_mat, s_vals, _ = torch.linalg.svd(c_tr.T, full_matrices=False)
        else:
            _, s_vals, vh_mat = torch.linalg.svd(c_tr, full_matrices=False)
            v_mat = vh_mat.T
        evals = s_vals.square()
        nu = max(float(evals.sum().item()) / d, eps)
        y_va = x_va - mu_tr
        proj_va = y_va @ v_mat  # [n_va, r]
        y_sq_sum = float(y_va.square().sum().item())
        proj_col_sq = proj_va.square().sum(dim=0)  # [r]
        tail_sq = max(0.0, y_sq_sum - float(proj_col_sq.sum().item()))
        fold_svd_cache.append((evals, nu, len(va_idx), tail_sq, proj_col_sq))

    def eval_cv_nll(lam: float) -> float:
        lam_c = max(1e-5, min(1.0, float(lam)))
        tot_nll = 0.0
        tot_rows = 0
        for evals, nu, n_va, tail_sq, proj_col_sq in fold_svd_cache:
            r = int(evals.shape[0])
            ridge = max(lam_c * nu, eps)
            shrunk_ev = (1.0 - lam_c) * evals + ridge
            logdet = float(torch.log(shrunk_ev).sum().item()) + float(d - r) * math.log(ridge)
            quad = (tail_sq / ridge + float((proj_col_sq / shrunk_ev).sum().item())) / n_va
            tot_nll += 0.5 * (logdet + quad) * n_va
            tot_rows += n_va
        return tot_nll / max(1, tot_rows)

    best_lam = rho_lw if rho_lw > 0.0 else 0.15
    best_nll = float("inf")
    for cand in grid:
        nll = eval_cv_nll(cand)
        if nll < best_nll:
            best_nll = nll
            best_lam = cand

    plugin_nll = eval_cv_nll(max(1e-4, rho_lw))
    return ShrinkageSelectionReport(
        optimal_shrinkage=best_lam,
        plug_in_ledoit_wolf=rho_lw,
        best_cv_neg_log_likelihood=best_nll,
        plugin_cv_neg_log_likelihood=plugin_nll,
        num_rows=n,
        num_groups=len(unique_groups),
        d_model=d,
    )


def fit_generic_qa_shrinkage_whitener_from_states(
    x_bg: torch.Tensor,
    doc_groups: Sequence[int] | None = None,
    *,
    n_folds: int = 5,
    shrinkage_override: float | None = None,
    outlier_coords: Sequence[int] | None = None,
    eps: float = 1e-12,
) -> tuple[WhitenerState, ShrinkageSelectionReport]:
    """Fit a zero-leakage Ledoit-Wolf shrinkage whitener from harvested Generic-QA states."""
    report = select_group_cv_shrinkage(
        x_bg,
        doc_groups,
        n_folds=n_folds,
        eps=eps,
    )
    chosen_lam = report.optimal_shrinkage if shrinkage_override is None else float(shrinkage_override)
    ws = fit_ledoit_wolf(
        x_bg,
        shrinkage_override=chosen_lam,
        eps=eps,
        outlier_coords=outlier_coords,
    )
    return ws, report
