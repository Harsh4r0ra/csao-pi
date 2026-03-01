# CSAO-pi Meal Completion System

End-to-end scaffold for:
- Meal Knowledge Graph (MKG)
- Neural Algorithmic Reasoner (NAR) 4-step pipeline
- Contrastive trajectory learner (InfoNCE)
- Pareto-optimal controller
- FastAPI backend + WebSocket trace stream
- React demo frontend ("Meal Composer Pro")

## Quick Start

### 1) Backend

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn api.main:app --reload
```

API:
- `GET /health`
- `POST /recommend`
- `WS /ws/trace`

Example payload:

```json
{
  "cart_items": ["Biryani"],
  "context": "dinner_feast",
  "top_k": 5
}
```

### 2) Tests

```bash
pytest tests/test_models.py
pytest tests/test_trajectory.py
pytest tests/test_api.py
```

### 3) Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend expects backend at `http://127.0.0.1:8000`.

## Real Data Integration Next

`src/data/dataset.py` currently uses `MockMealDataset` for rapid prototyping.
Add Recipe1M+/FlavorDB loaders in this module and switch the API startup path to real dataset objects.
