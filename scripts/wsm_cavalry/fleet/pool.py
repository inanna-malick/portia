"""Single-account fleet provisioning and coordinated teardown."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .. import fleet as _pkg


class ColabCavalryPool:
    """Single-account, multi-session (`max_concurrent_sessions <= 2`, e.g. `wsm-l4` + `wsm-l4-2`)
    Colab GPU worker pool with strict OpSec / ToS anti-ban guards and fail-safe `colab stop` teardown.
    """

    def __init__(
        self,
        leases: Sequence[_pkg.ColabWorkerLease],
        *,
        provision_parallelism: int | None = None,
    ) -> None:
        if not leases:
            raise ValueError("ColabCavalryPool requires at least one ColabWorkerLease")
        if len(leases) > _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
            raise _pkg.SingleAccountPolicyError(
                f"ColabCavalryPool refuses {len(leases)} concurrent sessions "
                f"(MAX_CONCURRENT_COLAB_SESSIONS={_pkg.MAX_CONCURRENT_COLAB_SESSIONS})"
            )

        seen_names: set[str] = set()
        seen_configs: set[Path] = set()
        seen_accounts: set[str] = set()
        seen_adc_paths: set[Path | None] = set()

        for lease in leases:
            if lease.session_name in seen_names:
                raise ValueError(f"Duplicate session_name in ColabCavalryPool: {lease.session_name!r}")
            seen_names.add(lease.session_name)
            seen_accounts.add(lease.account_id)
            adc_resolved = (
                _pkg.Path(lease.adc_credentials_path).resolve()
                if lease.adc_credentials_path is not None
                else None
            )
            seen_adc_paths.add(adc_resolved)
            if lease.config_state_path is not None:
                cfg_p = _pkg.Path(lease.config_state_path).resolve()
                if cfg_p in seen_configs:
                    raise ValueError(
                        f"Concurrent ColabWorkerLeases must not share config_state_path {cfg_p}; "
                        "isolate one sessions.json per session"
                    )
                seen_configs.add(cfg_p)

        if len(seen_accounts) > 1 or len(seen_adc_paths) > 1:
            raise _pkg.SingleAccountPolicyError(
                "Multi-account Colab multiplexing from the same machine/IP is forbidden by OpSec/ToS policy; "
                f"observed accounts={sorted(seen_accounts)!r}, adc_credentials={sorted(str(p) for p in seen_adc_paths)!r}"
            )

        self._leases: tuple[_pkg.ColabWorkerLease, ...] = tuple(leases)
        self._provision_parallelism = provision_parallelism
        self._entered = False
        self._lock = _pkg.threading.RLock()

    @classmethod
    def from_single_account(
        cls,
        slot: _pkg.ColabAccountSlot | None = None,
        *,
        state_root: str | Path,
        session_names: Sequence[str] | None = None,
        max_concurrent_sessions: int = _pkg.MAX_CONCURRENT_COLAB_SESSIONS,
        gpu_tiers: Sequence[str] = ("L4",),
        keep_warm: bool = False,
        warm_sessions: Sequence[str] = (),
        reuse_existing: bool = False,
        adc_credentials_path: str | Path | None = None,
        colab_bin: str | Path | None = None,
        ca_bundle_path: Path = _pkg.NIXOS_CA_BUNDLE,
        base_env: Mapping[str, str] | None = None,
        runner: _pkg.CommandRunner | None = None,
    ) -> ColabCavalryPool:
        """Build a `<= 2`-session single-account pool (e.g. `wsm-l4` + `wsm-l4-2`) with isolated `--config` files."""
        effective_slot = slot or _pkg.ColabAccountSlot(
            adc_credentials_path=adc_credentials_path,
            max_concurrent_sessions=max_concurrent_sessions,
            gpu_tiers=tuple(gpu_tiers),
            session_names=tuple(session_names) if session_names is not None else None,
            warm_sessions=tuple(warm_sessions),
        )
        root = (
            _pkg.Path(effective_slot.config_state_dir).expanduser().resolve()
            if effective_slot.config_state_dir is not None
            else _pkg.Path(state_root).expanduser().resolve()
        )
        root.mkdir(parents=True, exist_ok=True)
        warm_set = set(effective_slot.warm_sessions) | {
            str(s).strip() for s in warm_sessions if str(s).strip()
        }

        leases: list[_pkg.ColabWorkerLease] = []
        for sess_name in effective_slot.resolved_session_names():
            is_warm_pin = sess_name in warm_set
            cfg_file = root / f"{sess_name}.sessions.json"
            leases.append(
                _pkg.ColabWorkerLease(
                    session_name=sess_name,
                    gpu_tier=effective_slot.gpu_tiers[0],
                    auth_mode=effective_slot.auth_mode,
                    adc_credentials_path=effective_slot.adc_credentials_path,
                    config_state_path=cfg_file,
                    gpu_fallback_tiers=effective_slot.gpu_tiers,
                    account_id=effective_slot.account_id,
                    keep_warm=(keep_warm or is_warm_pin),
                    reuse_existing=(reuse_existing or is_warm_pin),
                    high_mem=effective_slot.high_mem,
                    colab_bin=colab_bin,
                    ca_bundle_path=ca_bundle_path,
                    base_env=base_env,
                    runner=runner,
                )
            )
        return cls(leases)

    @classmethod
    def from_account_slots(
        cls,
        account_slots: Sequence[_pkg.ColabAccountSlot],
        *,
        state_root: str | Path,
        keep_warm: bool = False,
        reuse_existing: bool = False,
        colab_bin: str | Path | None = None,
        ca_bundle_path: Path = _pkg.NIXOS_CA_BUNDLE,
        base_env: Mapping[str, str] | None = None,
        runner: _pkg.CommandRunner | None = None,
    ) -> ColabCavalryPool:
        """Validate single-account policy (`len(account_slots) == 1`, `max_concurrent_sessions <= 2`) and build pool."""
        if not account_slots:
            raise ValueError("from_account_slots requires exactly one ColabAccountSlot")
        if len(account_slots) > 1:
            raise _pkg.SingleAccountPolicyError(
                f"Refusing {len(account_slots)} Google accounts from the same machine/IP; "
                "use a single authenticated ADC account with max_concurrent_sessions <= 2"
            )
        return cls.from_single_account(
            account_slots[0],
            state_root=state_root,
            keep_warm=keep_warm,
            reuse_existing=reuse_existing,
            colab_bin=colab_bin,
            ca_bundle_path=ca_bundle_path,
            base_env=base_env,
            runner=runner,
        )

    @property
    def leases(self) -> tuple[_pkg.ColabWorkerLease, ...]:
        return self._leases

    def __len__(self) -> int:
        return len(self._leases)

    def provision_all(self, *, timeout: float | None = 300.0) -> tuple[_pkg.ColabWorkerLease, ...]:
        """Provision all leases concurrently (`<= 2`); on failure, immediately stop newly booted leases."""
        with self._lock:
            if self._entered:
                return self._leases
            max_w = max(1, min(len(self._leases), self._provision_parallelism or len(self._leases)))
            provisioned: list[_pkg.ColabWorkerLease] = []
            errors: list[BaseException] = []

            with _pkg.ThreadPoolExecutor(max_workers=max_w) as pool:
                fut_map = {
                    pool.submit(lease.provision, timeout=timeout): lease for lease in self._leases
                }
                for fut in _pkg.as_completed(fut_map):
                    lease = fut_map[fut]
                    try:
                        fut.result()
                        provisioned.append(lease)
                    except BaseException as exc:
                        errors.append(exc)

            if errors:
                for ok_lease in provisioned:
                    ok_lease.stop(suppress_errors=True)
                raise errors[0]

            self._entered = True
            return self._leases

    def stop_all(self, *, force: bool = False, suppress_errors: bool = False) -> list[str]:
        """Stop all active leases where `keep_warm=False` (or all if `force=True`)."""
        with self._lock:
            self._entered = False
            max_w = max(1, len(self._leases))
            stopped_names: list[str] = []
            first_err: BaseException | None = None
            with _pkg.ThreadPoolExecutor(max_workers=max_w) as pool:
                fut_map = {
                    pool.submit(
                        lease.stop,
                        force=force,
                        suppress_errors=suppress_errors,
                    ): lease.session_name
                    for lease in self._leases
                }
                for fut in _pkg.as_completed(fut_map):
                    sname = fut_map[fut]
                    try:
                        if fut.result():
                            stopped_names.append(sname)
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
            if first_err is not None and not suppress_errors:
                raise first_err
            stopped_names.sort()
            return stopped_names

    def __enter__(self) -> ColabCavalryPool:
        self.provision_all()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.stop_all(suppress_errors=(exc_type is not None))
        return False
