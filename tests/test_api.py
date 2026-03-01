from fastapi.testclient import TestClient

from api.main import app


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_list_dishes() -> None:
    with TestClient(app) as client:
        response = client.get("/dishes")
        assert response.status_code == 200
        dishes = response.json()["dishes"]
        assert len(dishes) > 0
        assert "name" in dishes[0]
        assert "role" in dishes[0]


def test_recommend_basic() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/recommend",
            json={"cart_items": ["Biryani"], "context": "dinner_feast", "top_k": 3},
        )
        assert response.status_code == 200
        body = response.json()
        assert "recommendations" in body
        assert len(body["recommendations"]) == 3
        assert "trace" in body
        assert len(body["trace"]) == 4  # 4 NAR steps
        assert "selected" in body
        assert "explanation" in body
        assert "pareto_frontier_size" in body


def test_recommend_unknown_dish() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/recommend",
            json={"cart_items": ["Spaghetti Bolognese"], "context": "dinner_feast"},
        )
        assert response.status_code == 400


def test_recommend_context_variants() -> None:
    with TestClient(app) as client:
        for ctx in ("lunch_rush", "dinner_feast", "budget_mode"):
            response = client.post(
                "/recommend",
                json={"cart_items": ["Biryani", "Garlic Naan"], "context": ctx, "top_k": 4},
            )
            assert response.status_code == 200


def test_recommend_objectives_present() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/recommend",
            json={"cart_items": ["Biryani"], "context": "dinner_feast", "top_k": 5},
        )
        body = response.json()
        rec = body["recommendations"][0]
        assert "objectives" in rec
        assert set(rec["objectives"].keys()) == {"acceptance", "aov_lift", "diversity", "latency"}
