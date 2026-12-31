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
    assert est["allowed_with_current_key"] is False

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


def test_v21_portfolio_risk_and_calibration_tools(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_API_KEY", raising=False)
    blocked_risk = server.compute_portfolio_risk(
        positions=[100_000.0, 100_000.0],
        volatilities=[0.2, 0.25],
    )
    assert blocked_risk["ok"] is False
    assert blocked_risk["error_type"] == "PermissionDeniedError"

    monkeypatch.setenv("PROMETHEUS_API_KEY", "pmt_live_private_test")
    est_cal = server.estimate_compute_cost(
        {
            "simulation_type": "Calibration",
            "s_0": 100.0,
            "risk_free_rate": 0.05,
            "quotes": [
                {"strike": 90.0 + 5.0 * i, "time_to_maturity": 1.0, "option_type": "Call", "implied_vol": 0.2}
                for i in range(5)
            ],
            "n_starts": 8,
        }
    )
    assert est_cal["ok"] is True
    assert est_cal["ops_eff"] == 5_000_000
    assert est_cal["estimated_credits_cost"] == 0.05


def test_demo_firewall_allows_gbm_100k_and_blocks_barrier(monkeypatch):
    monkeypatch.delenv("PROMETHEUS_API_KEY", raising=False)

    est_ok = server.estimate_compute_cost(
        {
            "simulation_type": "European",
            "s_0": 100.0,
            "strike": 100.0,
            "volatility": 0.2,
            "time_to_maturity": 1.0,
            "risk_free_rate": 0.05,
            "option_type": "Call",
            "n_simulations": 100_000,
        }
    )
    assert est_ok["ok"] is True
    assert est_ok["allowed_with_current_key"] is True

    blocked_bar = server.price_gbm_option(
        simulation_type="Barrier",
        s_0=100.0,
        strike=100.0,
        volatility=0.25,
        time_to_maturity=1.0,
        risk_free_rate=0.05,
        n_simulations=10_000,
        m_steps=10,
        barrier_type="DownAndOut",
        barrier_level=85.0,
    )
    assert blocked_bar["ok"] is False
    assert blocked_bar["error_type"] == "PermissionDeniedError"


def test_v21_portfolio_risk_and_calibration_mocked_execution(monkeypatch):
    from prometheus_qengine import HestonCalibrationResult, PortfolioRiskResult

    monkeypatch.setenv("PROMETHEUS_API_KEY", "pmt_live_private_test")

    fake_risk = PortfolioRiskResult(
        id="11111111-1111-1111-1111-111111111111",
        user_id="22222222-2222-2222-2222-222222222222",
        model_type="StudentT",
        credits_cost=0.0189,
        ops_eff=1_890_000,
        created_at="2026-12-30T00:00:00Z",
        num_assets=2,
        horizon_years=10.0 / 252.0,
        distribution="StudentT",
        df=5.0,
        n_simulations=100_000,
        expected_pnl=100.0,
        portfolio_volatility=5000.0,
        metrics=[],
    )
    fake_cal = HestonCalibrationResult(
        id="33333333-3333-3333-3333-333333333333",
        user_id="22222222-2222-2222-2222-222222222222",
        model_type="Heston",
        credits_cost=0.05,
        ops_eff=5_000_000,
        created_at="2026-12-30T00:00:00Z",
        v_0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.7,
        calibrate_bates=False, feller_satisfied=True, converged=True,
        iterations_total=50, n_starts_used=8,
        objective_value=0.0, rmse_price=0.0, rmse_iv_bps=0.0001, max_abs_iv_error_bps=0.0002,
        quotes_fit=[],
        heston_option_template={"simulation_type": "Heston", "v_0": 0.04},
    )

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.last_idempotency_replay = False
    mock_client.last_rate_limit = {"X-RateLimit-Remaining": "9"}
    mock_client.compute_portfolio_risk.return_value = fake_risk
    mock_client.calibrate_heston.return_value = fake_cal
    monkeypatch.setattr(server, "_make_client", lambda: (mock_client, False))

    r_out = server.compute_portfolio_risk(positions=[100_000.0, 100_000.0], volatilities=[0.2, 0.25])
    assert r_out["ok"] is True
    assert r_out["result"]["ops_eff"] == 1_890_000

    c_out = server.calibrate_heston_surface(
        s_0=100.0,
        risk_free_rate=0.05,
        quotes=[
            {"strike": 90.0 + 5.0 * i, "time_to_maturity": 1.0, "option_type": "Call", "implied_vol": 0.2}
            for i in range(5)
        ],
    )
    assert c_out["ok"] is True
    assert c_out["result"]["rho"] == -0.7