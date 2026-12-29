from unittest.mock import MagicMock

from prometheus_qengine import PollingTimeoutError, SimulationResult
from prometheus_qengine_mcp import server


def test_estimate_compute_cost_single_and_batch(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_API_KEY", raising=False)

    # 3D Autocallable FullCrossGamma: 10_000 * 4 * 3.30 * 1.75 = 231_000 OPS_eff
    est = server.estimate_compute_cost(
        {
            "simulation_type": "MultiAsset",
            "payoff_type": "Autocallable",
            "s_0": [100.0, 100.0, 100.0],
            "volatilities": [0.30, 0.35, 0.40],
            "equicorrelation_rho": 0.55,
            "time_to_maturity": 1.0,
            "risk_free_rate": 0.05,
            "n_simulations": 10_000,
            "m_steps": 4,
            "greeks_mode": "FullCrossGamma",
        }
    )
    assert est["ok"] is True
    assert est["ops_eff"] == 231_000
    assert est["cholesky_psd_valid"] is True
    assert est["execution_plane"] == "SYNC_API"
    assert est["allowed_with_current_key"] is True

    # Non-PSD matrix rejected locally before hitting network
    bad = server.estimate_compute_cost(
        {
            "simulation_type": "MultiAsset",
            "payoff_type": "Basket",
            "s_0": [100.0, 100.0, 100.0],
            "volatilities": [0.2, 0.2, 0.2],
            "corr_matrix": [
                [1.0, 0.9, 0.9],
                [0.9, 1.0, -0.9],
                [0.9, -0.9, 1.0],
            ],
            "strike": 100.0,
            "time_to_maturity": 1.0,
            "risk_free_rate": 0.05,
            "n_simulations": 10_000,
        }
    )
    assert bad["ok"] is False
    assert bad["error_type"] == "LocalValidationError"


def test_spend_guardrail_blocks_runaway_agent(monkeypatch):
    monkeypatch.setenv("PROMETHEUS_API_KEY", "pmt_live_private_test")
    monkeypatch.setenv("PROMETHEUS_MAX_COST_CR_PER_CALL", "1.0")

    # 1,000,000 * 252 = 252M OPS_eff = 2.52 Cr > 1.0 Cr guardrail
    resp = server.price_gbm_option(
        simulation_type="Asian",
        s_0=100.0,
        strike=100.0,
        volatility=0.25,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        n_simulations=1_000_000,
        m_steps=252,
    )
    assert resp["ok"] is False
    assert resp["error_type"] == "SpendGuardrailExceeded"


def test_price_gbm_and_polling_timeout_handling(monkeypatch):
    monkeypatch.setenv("PROMETHEUS_API_KEY", "pmt_live_private_test")

    fake_res = SimulationResult(
        id="11111111-1111-1111-1111-111111111111",
        user_id="22222222-2222-2222-2222-222222222222",
        simulation_type="European",
        model_type="GBM",
        credits_cost=0.001,
        ops_eff=100_000,
        created_at="2026-12-28T00:00:00Z",
        fair_value=9.227005,
        delta=0.588123,
    )
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.last_idempotency_replay = False
    mock_client.last_rate_limit = {"X-RateLimit-Remaining": "9"}
    mock_client.price.return_value = fake_res

    monkeypatch.setattr(server, "_make_client", lambda: (mock_client, False))

    ok_resp = server.price_gbm_option(
        simulation_type="European",
        s_0=100.0,
        strike=100.0,
        volatility=0.20,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        dividend_yield=0.02,
        n_simulations=100_000,
        seed=42,
    )
    assert ok_resp["ok"] is True
    assert ok_resp["result"]["fair_value"] == 9.227005

    # PollingTimeoutError returns clean recoverable task_id JSON
    mock_client.price.side_effect = PollingTimeoutError("Timed out", task_id="deadbeef-0000")
    to_resp = server.price_heston_bates_option(
        s_0=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        v_0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.30,
        rho=-0.70,
        n_simulations=50_000,
        m_steps=64,
    )
    assert to_resp["ok"] is False
    assert to_resp["error_type"] == "PollingTimeoutError"
    assert to_resp["task_id"] == "deadbeef-0000"


def test_demo_key_blocks_batch_locally(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_API_KEY", raising=False)

    resp = server.price_batch_options(
        items=[
            {
                "simulation_type": "European",
                "s_0": 100.0,
                "strike": 95.0,
                "volatility": 0.2,
                "time_to_maturity": 1.0,
                "risk_free_rate": 0.05,
                "option_type": "Call",
                "n_simulations": 10_000,
            },
            {
                "simulation_type": "European",
                "s_0": 100.0,
                "strike": 105.0,
                "volatility": 0.2,
                "time_to_maturity": 1.0,
                "risk_free_rate": 0.05,
                "option_type": "Call",
                "n_simulations": 10_000,
            },
        ]
    )
    assert resp["ok"] is False
    assert resp["error_type"] == "PermissionDeniedError"


def test_mcp_v2_server_instance():
    from mcp.server.mcpserver import MCPServer

    assert isinstance(server.mcp, MCPServer)
    assert server.mcp.name == "prometheus-quant-engine"