# Prometheus Quant Engine: Official MCP Server (`prometheus-qengine-mcp`)

[![PyPI version](https://badge.fury.io/py/prometheus-qengine-mcp.svg)](https://badge.fury.io/py/prometheus-qengine-mcp)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Official **Model Context Protocol (MCP)** server for **[Prometheus Quant Engine v2.0](https://prometheusquantengine.com)**.

Connect Claude Desktop, Cursor, Windsurf, Claude Code, or custom AI agents directly to a bare-metal **C++20 / AVX2 / OpenMP** Monte Carlo pricing engine supporting:

* **GBM 1D:** European, Arithmetic Asian (TWAP), and Discrete / Continuous Brownian-Bridge Barriers (`dividend_yield`, `seed`).
* **Stochastic Volatility & Jumps:** Andersen (2008) QE-M **Heston** + **Bates** compound Poisson jumps with Feller condition telemetry.
* **Correlated Multi-Asset (`d` in `[2, 20]`):** Cholesky PSD Arithmetic Baskets, Worst-Of, Best-Of, and Phoenix Memory **Autocallables** with full symmetric **Cross-Gamma** matrices.
* **Atomic `/batch`:** Price 2 to 50 heterogeneous contracts in one Escrow call.
* **Agent Spend Guardrail:** Built-in `PROMETHEUS_MAX_COST_CR_PER_CALL` (default `5.0 Cr`) blocks runaway LLM compute requests locally before touching your ledger.

## Zero-Friction Quickstart (Claude Desktop / Cursor)

Run directly with `uvx` (no manual virtualenv needed). If `PROMETHEUS_API_KEY` is omitted, the server starts with the **Public Demo Key** (`<= 1,000,000 OPS_eff` per call). For full capacity and `/batch`, claim **5.00 Free Credits (`500M OPS_eff`)** at [prometheusquantengine.com](https://prometheusquantengine.com).

### Claude Desktop (`claude_desktop_config.json`) / Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "prometheus-quant": {
      "command": "uvx",
      "args": ["prometheus-qengine-mcp"],
      "env": {
        "PROMETHEUS_API_KEY": "pmt_live_your_api_key_here",
        "PROMETHEUS_MAX_COST_CR_PER_CALL": "5.0"
      }
    }
  }
}
```

### Or Install via `pip`

```bash
pip install prometheus-qengine-mcp
prometheus-qengine-mcp
```

## Available MCP Tools

| Tool | Description |
| :--- | :--- |
| `estimate_compute_cost` | Zero-cost local validator (`OPS_eff`, Cr cost, Feller check, Cholesky PSD check, sync vs async routing). |
| `price_gbm_option` | Prices `European`, `Asian`, or `Barrier` (`discrete` / `continuous` Brownian Bridge) with 7-point CRN Greeks. |
| `price_heston_bates_option` | Prices Andersen QE-M `Heston` or `Bates` jump-diffusion across `European`, `Asian`, or `Barrier` payoffs. |
| `price_multi_asset_option` | Prices correlated `d in [2, 20]` `Basket`, `WorstOf`, `BestOf`, or Phoenix `Autocallable` with optional `FullCrossGamma`. |
| `price_batch_options` | Dispatches 2 to 50 heterogeneous options atomically via `POST /api/v1/simulations/batch`. |
| `get_account_balance` | Returns live credit balance, tier status, and approximate `OPS_eff` capacity. |
| `get_simulation_result` | Fetches a persisted simulation matrix by UUID. |
| `get_recent_simulations` | Lists recent historical executions. |
| `check_async_task` | Checks or resumes polling for an offloaded AWS SQS / Fargate Spot `task_id`. |

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `PROMETHEUS_API_KEY` | `pmt_live_public_colab_demo` | Private `X-API-Key` from Dashboard -> Account Settings. |
| `PROMETHEUS_BASE_URL` | `https://api.prometheusquantengine.com/api/v1` | Optional API endpoint override (e.g. dedicated VPC or on-premise deployments). |
| `PROMETHEUS_MAX_COST_CR_PER_CALL` | `5.0` | Local safety ceiling in Credits per tool call (`0` disables cap). |
| `PROMETHEUS_MAX_WAIT_SECONDS` | `180` | Max seconds to poll async Fargate Spot jobs before returning recoverable `task_id`. |

## Legal Disclaimer

Prometheus Quant Engine provides cloud numerical computation software and is **not** a registered broker-dealer or investment advisor. Stochastic outputs do not constitute financial or trading advice.

## License

This MCP server is distributed under the MIT License. See [`LICENSE`](https://github.com/Prometheus-Quant-Engineering/prometheus-qengine-mcp/blob/main/LICENSE) for more information.