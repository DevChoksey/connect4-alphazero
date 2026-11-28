"""API tests for the FastAPI Connect Four AlphaZero backend."""

from fastapi.testclient import TestClient

from backend.app import app


client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"


def test_analyze_and_ai_move_flow():
    # Analyze position where Player 1 has 3 in a row at bottom cols 0,1,2 -> col 3 wins
    resp = client.post(
        "/api/analyze",
        json={"moves": [0, 6, 1, 6, 2, 5], "simulations": 120, "include_solver": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["state"]["ply"] == 6
    assert data["mcts"]["action"] == 3
    assert data["mcts"]["win_chance"] > 80.0
    assert abs(sum(data["mcts"]["visit_probs"]) - 1.0) < 1e-3

    # AI move completes the 4-in-a-row
    resp2 = client.post(
        "/api/ai-move",
        json={"moves": [0, 6, 1, 6, 2, 5], "simulations": 120},
    )
    assert resp2.status_code == 200
    d2 = resp2.json()
    assert d2["played_col"] == 3
    assert d2["state"]["is_terminal"] is True
    assert d2["state"]["winner"] == 1
    assert d2["state"]["winning_line"] is not None


def test_solver_oracle_and_telemetry_endpoints():
    # 10-ply midgame activates Exact Solver automatically via fast_solver.mjs
    resp = client.post(
        "/api/analyze",
        json={"moves": [3, 3, 3, 3, 2, 4, 2, 4, 2, 2], "simulations": 64, "include_solver": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["solver"]["available"] is True
    assert data["solver"]["exact"] is True
    assert data["solver"]["score"] == 4
    assert data["solver"]["best_move"] == 1

    sm = client.post("/api/solver-move", json={"moves": [3, 3, 3, 3, 2, 4, 2, 4, 2, 2]})
    assert sm.status_code == 200
    assert sm.json()["played_col"] == 1

    assert client.get("/api/training-history").status_code == 200
    assert client.get("/api/showcase-games").status_code == 200
