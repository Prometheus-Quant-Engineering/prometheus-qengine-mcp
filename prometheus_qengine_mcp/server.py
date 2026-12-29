"""
Prometheus Quant Engine v2.0 — Official Model Context Protocol (MCP) Server.

Exposes bare-metal C++20/AVX2 Monte Carlo pricing (GBM, Heston QE-M / Bates,
Multi-Asset Cholesky & Phoenix Autocallables, atomic /batch) and local OPS_eff
cost estimation to Claude Desktop, Cursor, Windsurf, and autonomous quant agents.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from prometheus_qengine import (
    APIValidationError,
    AsianOption,
    AuthenticationError,
    AutocallableOption,
    BarrierOption,
    BarrierType,
    BatchSimulationRequest,
    EngineComputationError,
    EuropeanOption,
    HestonOption,
    HestonPayoffType,
    IdempotencyConflictError,
    InsufficientCreditsError,
    MAX_OPS_EFF_PER_REQUEST,
    MonitoringType,
    MultiAssetGreeksMode,
    MultiAssetOption,
    MultiAssetPayoffType,
    OPS_EFF_PER_CREDIT,
    OptionType,
    PermissionDeniedError,
    PollingTimeoutError,
    PrometheusClient,
    PrometheusError,
    RateLimitError,
    SYNC_THRESHOLD_OPS_EFF,
    build_equicorrelation_matrix,
)

from prometheus_qengine.models import SimulationPayload

DEMO_API_KEY = "pmt_live_public_colab_demo"
DEFAULT_BASE_URL = "https://api.prometheusquantengine.com/api/v1"
DEFAULT_MAX_COST_CR = 5.0

mcp = MCPServer(
    "prometheus-quant-engine",
    instructions=(
        "Cloud numerical computation server for Prometheus Quant Engine v2.0 "
        "(C++20/AVX2/OpenMP Monte Carlo). Always call `estimate_compute_cost` first "
        "for heavy matrices or multi-asset Cross-Gamma workloads before dispatching "
        "billable computations. Outputs are stochastic numerical approximations, "
        "not financial or investment advice."
    ),
)



# ==============================================================================
# CONFIGURATION & GUARDRAILS
# ==============================================================================


def _get_api_key() -> tuple[str, bool]:
    raw = os.getenv("PROMETHEUS_API_KEY", "").strip()
    if not raw:
        return DEMO_API_KEY, True
    return raw, raw == DEMO_API_KEY


def _get_base_url() -> str:
    return os.getenv("PROMETHEUS_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")


def _get_timeout() -> int:
    try:
        return max(5, int(os.getenv("PROMETHEUS_TIMEOUT", "60")))
    except ValueError:
        return 60


def _get_max_wait_seconds() -> float:
    try:
        return max(10.0, float(os.getenv("PROMETHEUS_MAX_WAIT_SECONDS", "180")))
    except ValueError:
        return 180.0


def _get_max_cost_cap_cr() -> Optional[float]:
    raw = os.getenv("PROMETHEUS_MAX_COST_CR_PER_CALL", str(DEFAULT_MAX_COST_CR)).strip()
    if raw == "" or raw.lower() in ("none", "unlimited", "0", "0.0"):
        return None
    try:
        val = float(raw)
        return val if val > 0 else None
    except ValueError:
        return DEFAULT_MAX_COST_CR


def _make_client() -> tuple[PrometheusClient, bool]:
    api_key, is_demo = _get_api_key()
    client = PrometheusClient(
        api_key=api_key,
        base_url=_get_base_url(),
        timeout=_get_timeout(),
        max_wait_seconds=_get_max_wait_seconds(),
    )
    return client, is_demo


def _check_spend_guardrail(ops_eff: int, cost_cr: float, is_demo: bool) -> Optional[dict[str, Any]]:
    if is_demo and ops_eff > 1_000_000:
        return {
            "ok": False,
            "error_type": "DemoLimitExceeded",
            "message": (
                f"Public demo key is capped at 1,000,000 OPS_eff (requested: {ops_eff:,} OPS_eff)."
            ),
            "hint": (
                "Reduce n_simulations/m_steps, or set PROMETHEUS_API_KEY to a private key "
                "(claim 5.00 free Cr = 500M OPS_eff at https://prometheusquantengine.com)."
            ),
        }

    cap = _get_max_cost_cap_cr()
    if not is_demo and cap is not None and cost_cr > cap:
        return {
            "ok": False,
            "error_type": "SpendGuardrailExceeded",
            "message": (
                f"Estimated cost ({cost_cr:.6f} Cr / {ops_eff:,} OPS_eff) exceeds local MCP "
                f"safety guardrail PROMETHEUS_MAX_COST_CR_PER_CALL={cap:.6f} Cr."
            ),
            "hint": (
                "Reduce n_simulations/m_steps, switch MultiAsset greeks_mode to "
                "'FirstOrderAndDiag' or 'PriceOnly', or raise PROMETHEUS_MAX_COST_CR_PER_CALL."
            ),
        }
    return None


def _format_error(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        return {
            "ok": False,
            "error_type": "LocalValidationError",
            "message": first.get("msg", str(exc)),
            "details": exc.errors(),
        }
    if isinstance(exc, ValueError):
        return {"ok": False, "error_type": "LocalValidationError", "message": str(exc)}
    if isinstance(exc, PollingTimeoutError):
        return {
            "ok": False,
            "error_type": "PollingTimeoutError",
            "task_id": exc.task_id,
            "message": str(exc),
            "hint": f"Do not resubmit (avoid double work). Call check_async_task(task_id='{exc.task_id}', wait=True).",
        }
    if isinstance(exc, InsufficientCreditsError):
        return {
            "ok": False,
            "error_type": "InsufficientCreditsError",
            "message": str(exc),
            "hint": "Top up Pay-As-You-Go Compute Credits at https://prometheusquantengine.com/dashboard/billing.",
        }
    if isinstance(exc, RateLimitError):
        return {
            "ok": False,
            "error_type": "RateLimitError",
            "retry_after": exc.retry_after,
            "message": str(exc),
            "hint": "Wait retry_after seconds or combine multiple pricings into price_batch_options.",
        }
    if isinstance(
        exc,
        (
            AuthenticationError,
            PermissionDeniedError,
            IdempotencyConflictError,
            APIValidationError,
            EngineComputationError,
            PrometheusError,
        ),
    ):
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "status_code": exc.status_code,
            "message": str(exc),
        }
    return {"ok": False, "error_type": type(exc).__name__, "message": str(exc)}


def _parse_payload_dict(item: dict[str, Any]) -> SimulationPayload:
    """Validates a raw dict into a typed v2.0 SDK option model (including Cholesky PSD & OPS_eff cap)."""
    data = dict(item)
    sim_type = str(data.get("simulation_type", "")).strip()

    if sim_type == "European":
        return EuropeanOption.model_validate(data)
    if sim_type == "Asian":
        return AsianOption.model_validate(data)
    if sim_type == "Barrier":
        return BarrierOption.model_validate(data)
    if sim_type == "Heston":
        return HestonOption.model_validate(data)
    if sim_type == "MultiAsset":
        if "corr_matrix" not in data and "equicorrelation_rho" in data:
            rho = float(data.pop("equicorrelation_rho"))
            s_0 = data.get("s_0") or []
            data["corr_matrix"] = build_equicorrelation_matrix(len(s_0), rho)
        else:
            data.pop("equicorrelation_rho", None)
        if str(data.get("payoff_type", "")).strip() == "Autocallable":
            return AutocallableOption.model_validate(data)
        return MultiAssetOption.model_validate(data)

    raise ValueError(
        f"Unsupported simulation_type '{sim_type}'. "
        "Expected one of: 'European', 'Asian', 'Barrier', 'Heston', 'MultiAsset'."
    )


def _format_simulation_result(res: Any, client: PrometheusClient, is_demo: bool) -> dict[str, Any]:
    return {
        "ok": True,
        "demo_mode": is_demo,
        "idempotency_replay": client.last_idempotency_replay,
        "rate_limit": client.last_rate_limit,
        "result": res.model_dump(mode="json", exclude_none=True),
    }


# ==============================================================================
# MCP RESOURCE: CANONICAL PRICING & ENGINE SPECIFICATION
# ==============================================================================


@mcp.resource("prometheus://pricing-spec")
def get_pricing_specification() -> str:
    """Returns canonical OPS_eff metering formulas, model weights, caps, and rate limits."""
    return (
        "Prometheus Quant Engine v2.0 — Compute Metering & Limits\n"
        f"- Unit: 1.000000 Cr = {int(OPS_EFF_PER_CREDIT):,} OPS_eff\n"
        f"- Sync API Control Plane: <= {SYNC_THRESHOLD_OPS_EFF:,} OPS_eff\n"
        f"- Async AWS SQS / Fargate Spot Data Plane: > {SYNC_THRESHOLD_OPS_EFF:,} OPS_eff\n"
        f"- Hard Cap per Single or /batch Request: {MAX_OPS_EFF_PER_REQUEST:,} OPS_eff (20.00 Cr)\n"
        "- Public Demo Key Cap: 1,000,000 OPS_eff (POST /simulations only; /batch blocked)\n"
        "- Formula: OPS_eff = ceil(N * M * d_eff(d) * w_model * w_greeks)\n"
        "  * d_eff(d) = d * (1 + 0.05 * (d - 1))\n"
        "  * w_model: GBM/MultiAsset=1.0, Barrier Continuous=1.3, Heston QE-M=3.5, Bates Jumps=4.5\n"
        "  * w_greeks (MultiAsset): PriceOnly=1.0, FirstOrderAndDiag=1.5, FullCrossGamma=1.0 + 0.25*d\n"
        "- Rate Limits: Standard 10 req/min (3 heavy/min >50M); Premium 100 req/min (15 heavy/min >50M)\n"
        "- Disclaimer: Cloud numerical computation software; not investment or financial advice.\n"
    )


# ==============================================================================
# MCP TOOLS
# ==============================================================================


@mcp.tool()
def estimate_compute_cost(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Offline zero-cost pre-flight validator and OPS_eff cost estimator.

    Validates all parameters (including Cholesky PSD correlation matrices, barrier bounds,
    Feller condition for Heston/Bates, and the 2B OPS_eff cap) without hitting the network.
    Accepts either a single simulation dict (with `simulation_type`) or a batch dict
    `{"items": [...]}`.
    """
    try:
        _, is_demo = _get_api_key()
        if "items" in payload:
            parsed_items = [_parse_payload_dict(item) for item in payload["items"]]
            batch = BatchSimulationRequest(
                items=parsed_items,
                batch_label=payload.get("batch_label"),
            )
            ops_eff = batch.estimate_ops_eff()
            cost_cr = batch.estimate_cost()
            return {
                "ok": True,
                "kind": "batch",
                "total_items": len(parsed_items),
                "ops_eff": ops_eff,
                "estimated_credits_cost": cost_cr,
                "execution_plane": "SYNC_API" if ops_eff <= SYNC_THRESHOLD_OPS_EFF else "ASYNC_FARGATE_SPOT",
                "allowed_with_current_key": not is_demo,
                "spend_guardrail_cr": _get_max_cost_cap_cr(),
            }

        opt = _parse_payload_dict(payload)
        ops_eff = opt.estimate_ops_eff()
        cost_cr = opt.estimate_cost()
        out: dict[str, Any] = {
            "ok": True,
            "kind": "single",
            "simulation_type": opt.simulation_type.value,
            "ops_eff": ops_eff,
            "estimated_credits_cost": cost_cr,
            "execution_plane": "SYNC_API" if ops_eff <= SYNC_THRESHOLD_OPS_EFF else "ASYNC_FARGATE_SPOT",
            "allowed_with_current_key": (ops_eff <= 1_000_000) if is_demo else True,
            "spend_guardrail_cr": _get_max_cost_cap_cr(),
        }
        if isinstance(opt, HestonOption):
            out["model_type"] = "Bates" if opt.is_bates else "Heston"
            out["feller_satisfied"] = opt.is_feller_satisfied
        if isinstance(opt, MultiAssetOption):
            out["cholesky_psd_valid"] = True
            out["num_assets"] = len(opt.s_0)
        return out
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def price_gbm_option(
    simulation_type: Literal["European", "Asian", "Barrier"],
    s_0: float,
    strike: float,
    volatility: float,
    time_to_maturity: float,
    risk_free_rate: float,
    option_type: Literal["Call", "Put"] = "Call",
    n_simulations: int = 100_000,
    dividend_yield: float = 0.0,
    m_steps: int = 252,
    barrier_type: Optional[Literal["DownAndOut", "DownAndIn", "UpAndOut", "UpAndIn"]] = None,
    barrier_level: Optional[float] = None,
    monitoring: Literal["discrete", "continuous"] = "discrete",
    seed: Optional[int] = None,
    label: Optional[str] = None,
) -> dict[str, Any]:
    """
    Price a 1D Geometric Brownian Motion option (European, Asian arithmetic TWAP, or Barrier)
    with full 7-point CRN Greeks (Delta, Gamma, Vega, Rho), 95% CI, and continuous yield q.

    - European: exact Geometric Control Variate (<5e-7 vs BSM).
    - Asian: arithmetic path average over m_steps with optimal-beta Geometric Asian CV.
    - Barrier: discrete (1.0x AVX2 branchless) or continuous (1.3x Brownian Bridge); emits is_gamma_stable.
    """
    try:
        ot = OptionType(option_type)
        if simulation_type == "European":
            opt: SimulationPayload = EuropeanOption(
                s_0=s_0,
                strike=strike,
                volatility=volatility,
                time_to_maturity=time_to_maturity,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                option_type=ot,
                n_simulations=n_simulations,
                seed=seed,
                label=label,
            )
        elif simulation_type == "Asian":
            opt = AsianOption(
                s_0=s_0,
                strike=strike,
                volatility=volatility,
                time_to_maturity=time_to_maturity,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                option_type=ot,
                n_simulations=n_simulations,
                m_steps=m_steps,
                seed=seed,
                label=label,
            )
        else:
            if barrier_type is None or barrier_level is None:
                raise ValueError("Barrier options require both barrier_type and barrier_level.")
            opt = BarrierOption(
                s_0=s_0,
                strike=strike,
                volatility=volatility,
                time_to_maturity=time_to_maturity,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                option_type=ot,
                n_simulations=n_simulations,
                m_steps=m_steps,
                barrier_type=BarrierType(barrier_type),
                barrier_level=barrier_level,
                monitoring=MonitoringType(monitoring.lower()),
                seed=seed,
                label=label,
            )

        client, is_demo = _make_client()
        blocked = _check_spend_guardrail(opt.estimate_ops_eff(), opt.estimate_cost(), is_demo)
        if blocked:
            client.close()
            return blocked

        with client:
            res = client.price(opt)
            return _format_simulation_result(res, client, is_demo)
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def price_heston_bates_option(
    s_0: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    v_0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    option_type: Literal["Call", "Put"] = "Call",
    payoff_type: Literal["European", "Asian", "Barrier"] = "European",
    dividend_yield: float = 0.0,
    n_simulations: int = 50_000,
    m_steps: int = 64,
    lambda_j: float = 0.0,
    mu_j: float = 0.0,
    sigma_j: float = 0.0,
    barrier_type: Optional[Literal["DownAndOut", "DownAndIn", "UpAndOut", "UpAndIn"]] = None,
    barrier_level: Optional[float] = None,
    monitoring: Literal["discrete", "continuous"] = "discrete",
    seed: Optional[int] = None,
    label: Optional[str] = None,
) -> dict[str, Any]:
    """
    Price a stochastic volatility Heston (Andersen 2008 QE-M, 3.5x weight) or Bates jump-diffusion
    option (when lambda_j > 0, 4.5x weight) across European, Asian, or Barrier payoffs.
    Returns Fair Value, 95% CI, Delta, Gamma, Spot Vega (dV/d(sqrt(v_0))), Rho, and feller_satisfied.
    """
    try:
        opt = HestonOption(
            payoff_type=HestonPayoffType(payoff_type),
            s_0=s_0,
            strike=strike,
            time_to_maturity=time_to_maturity,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            option_type=OptionType(option_type),
            n_simulations=n_simulations,
            m_steps=m_steps,
            v_0=v_0,
            kappa=kappa,
            theta=theta,
            xi=xi,
            rho=rho,
            lambda_j=lambda_j,
            mu_j=mu_j,
            sigma_j=sigma_j,
            barrier_type=BarrierType(barrier_type) if barrier_type else None,
            barrier_level=barrier_level,
            monitoring=MonitoringType(monitoring.lower()),
            seed=seed,
            label=label,
        )

        client, is_demo = _make_client()
        blocked = _check_spend_guardrail(opt.estimate_ops_eff(), opt.estimate_cost(), is_demo)
        if blocked:
            client.close()
            return blocked

        with client:
            res = client.price(opt)
            return _format_simulation_result(res, client, is_demo)
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def price_multi_asset_option(
    s_0: list[float],
    volatilities: list[float],
    time_to_maturity: float,
    risk_free_rate: float,
    payoff_type: Literal["Basket", "WorstOf", "BestOf", "Autocallable"] = "Autocallable",
    strike: float = 1.0,
    option_type: Literal["Call", "Put"] = "Call",
    dividend_yields: Optional[list[float]] = None,
    corr_matrix: Optional[list[list[float]]] = None,
    equicorrelation_rho: float = 0.5,
    weights: Optional[list[float]] = None,
    s_ref: Optional[list[float]] = None,
    n_simulations: int = 50_000,
    m_steps: int = 4,
    notional: float = 100.0,
    autocall_barrier: float = 1.0,
    coupon_barrier: float = 0.70,
    coupon_rate: float = 0.025,
    ki_barrier: float = 0.60,
    memory_coupon: bool = True,
    greeks_mode: Literal["PriceOnly", "FirstOrderAndDiag", "FullCrossGamma"] = "FirstOrderAndDiag",
    seed: Optional[int] = None,
    label: Optional[str] = None,
) -> dict[str, Any]:
    """
    Price a correlated multi-asset derivative (d in [2, 20]) via C++20 Cholesky Monte Carlo:
    Basket (supports negative spread weights), WorstOf, BestOf, or Phoenix Memory Autocallable.

    Provide either an explicit symmetric PSD `corr_matrix` OR leave it null to build an
    equicorrelation matrix from `equicorrelation_rho`. Set `greeks_mode='FullCrossGamma'`
    to obtain the symmetric d x d Cross-Gamma matrix.
    """
    try:
        resolved_corr = (
            corr_matrix
            if corr_matrix is not None
            else build_equicorrelation_matrix(len(s_0), equicorrelation_rho)
        )
        effective_m = m_steps if payoff_type == "Autocallable" else 1
        effective_ot = OptionType.PUT if payoff_type == "Autocallable" else OptionType(option_type)

        opt = MultiAssetOption(
            payoff_type=MultiAssetPayoffType(payoff_type),
            s_0=s_0,
            s_ref=s_ref,
            volatilities=volatilities,
            dividend_yields=dividend_yields,
            corr_matrix=resolved_corr,
            weights=weights,
            strike=strike,
            time_to_maturity=time_to_maturity,
            risk_free_rate=risk_free_rate,
            option_type=effective_ot,
            n_simulations=n_simulations,
            m_steps=effective_m,
            notional=notional,
            autocall_barrier=autocall_barrier,
            coupon_barrier=coupon_barrier,
            coupon_rate=coupon_rate,
            ki_barrier=ki_barrier,
            memory_coupon=memory_coupon,
            greeks_mode=MultiAssetGreeksMode(greeks_mode),
            seed=seed,
            label=label,
        )

        client, is_demo = _make_client()
        blocked = _check_spend_guardrail(opt.estimate_ops_eff(), opt.estimate_cost(), is_demo)
        if blocked:
            client.close()
            return blocked

        with client:
            res = client.price(opt)
            return _format_simulation_result(res, client, is_demo)
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def price_batch_options(
    items: list[dict[str, Any]],
    batch_label: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute 2 to 50 heterogeneous options in a single atomic `/batch` request with one
    Escrow deduction (requires private PROMETHEUS_API_KEY). Ideal for volatility surfaces,
    strike ladders, and multi-model comparisons (e.g. Heston vs Bates).
    """
    try:
        parsed_items = [_parse_payload_dict(item) for item in items]
        batch_req = BatchSimulationRequest(items=parsed_items, batch_label=batch_label)

        client, is_demo = _make_client()
        if is_demo:
            client.close()
            return {
                "ok": False,
                "error_type": "PermissionDeniedError",
                "message": "Atomic /batch execution requires a private PROMETHEUS_API_KEY.",
                "hint": "Claim 5.00 Free Cr (500M OPS_eff) at https://prometheusquantengine.com.",
            }

        blocked = _check_spend_guardrail(batch_req.estimate_ops_eff(), batch_req.estimate_cost(), is_demo)
        if blocked:
            client.close()
            return blocked

        with client:
            res = client.price_batch(batch_req)
            return {
                "ok": True,
                "idempotency_replay": client.last_idempotency_replay,
                "rate_limit": client.last_rate_limit,
                "batch": res.model_dump(mode="json", exclude_none=True),
            }
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def get_account_balance() -> dict[str, Any]:
    """Fetch the authenticated Prometheus account profile, live credit balance, and tier status."""
    try:
        client, is_demo = _make_client()
        if is_demo:
            client.close()
            return {
                "ok": True,
                "demo_mode": True,
                "message": (
                    "Running with public demo key (capped at 1,000,000 OPS_eff per call, "
                    "no persistence, /batch disabled). Set PROMETHEUS_API_KEY for a private ledger."
                ),
            }
        with client:
            profile = client.get_account()
            return {
                "ok": True,
                "account": profile.model_dump(mode="json"),
                "approx_ops_eff_capacity": int(profile.credits_balance * float(OPS_EFF_PER_CREDIT)),
            }
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def get_simulation_result(simulation_id: str) -> dict[str, Any]:
    """Retrieve a previously persisted simulation record (including Greeks/Cross-Gammas) by UUID."""
    try:
        client, is_demo = _make_client()
        if is_demo:
            client.close()
            return {
                "ok": False,
                "error_type": "PermissionDeniedError",
                "message": "History lookup requires a private PROMETHEUS_API_KEY.",
            }
        with client:
            sim = client.get_simulation(simulation_id)
            return {"ok": True, "result": sim.model_dump(mode="json", exclude_none=True)}
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def get_recent_simulations(skip: int = 0, limit: int = 10) -> dict[str, Any]:
    """List recent historical simulations persisted in the authenticated account."""
    try:
        client, is_demo = _make_client()
        if is_demo:
            client.close()
            return {
                "ok": False,
                "error_type": "PermissionDeniedError",
                "message": "History listing requires a private PROMETHEUS_API_KEY.",
            }
        clamped_limit = max(1, min(int(limit), 50))
        with client:
            sims = client.get_history(skip=max(0, int(skip)), limit=clamped_limit)
            return {
                "ok": True,
                "count": len(sims),
                "simulations": [s.model_dump(mode="json", exclude_none=True) for s in sims],
            }
    except Exception as exc:
        return _format_error(exc)


@mcp.tool()
def check_async_task(
    task_id: str,
    wait: bool = False,
    max_wait_seconds: float = 120.0,
) -> dict[str, Any]:
    """
    Check the status of an offloaded AWS SQS / Fargate Spot task by task_id,
    or set wait=True to resume polling until completion and fetch the full results.
    """
    try:
        client, is_demo = _make_client()
        if is_demo:
            client.close()
            return {
                "ok": False,
                "error_type": "PermissionDeniedError",
                "message": "Async task inspection requires a private PROMETHEUS_API_KEY.",
            }
        with client:
            if not wait:
                return {"ok": True, "task": client.get_task_status(task_id)}

            res = client.wait_for_task(task_id=task_id, max_wait_seconds=max_wait_seconds)
            if isinstance(res, list):
                return {
                    "ok": True,
                    "kind": "batch",
                    "results": [r.model_dump(mode="json", exclude_none=True) for r in res],
                }
            return {
                "ok": True,
                "kind": "single",
                "result": res.model_dump(mode="json", exclude_none=True),
            }
    except Exception as exc:
        return _format_error(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prometheus Quant Engine v2.0 MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio for Claude Desktop / Cursor / Windsurf)",
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
