# SatQuery

Ask questions about satellite imagery in plain language. Upload a scene or select an area on the map, then ask what is visible, how the area has changed, or what optical and radar images reveal together.

## Try a question

| Start with | Ask | Analysis |
| --- | --- | --- |
| One satellite image | “Where are the water bodies in this scene?” | Scene description and feature location |
| A location selected on the map | “How has the built-up area changed over the past five years?” | Comparison with historical imagery |
| Aligned optical and synthetic aperture radar (SAR) images | “Which features stand out in the radar and optical images?” | Optical–SAR fusion |

Choose **Quick** for a short answer or **Deep** for more detail. You can revisit saved conversations and export a PDF report.

For historical questions, select the location on the map first. The [routing code](orchestrator/graph.py) can fetch a reference image using default coordinates if the location is missing. Check that both images cover the same area and verify the acquisition dates before interpreting changes.

## How it works

The [React interface](frontend/src/App.jsx) sends the question and images to a FastAPI endpoint, either directly or through the [local webhook proxy](n8n/mock_n8n_server.py). A LangGraph workflow classifies the question, checks the inputs and selects a specialist.

| Service | Port | Responsibility |
| --- | --- | --- |
| [Orchestrator](orchestrator/main.py) | 8000 | Route queries, combine results and return an execution trace |
| [Specialist A](services/vqa_service/main.py) | 8001 | Answer questions about one scene and locate features |
| [Specialist B](services/changevqa_service/main.py) | 8002 | Compare images of the same area at two points in time |
| [Specialist C](models/serve_c.py) | 8003 | Process paired optical and radar imagery |

The response includes an answer, a confidence score and an execution trace. Some results also include an image overlay. Treat these outputs as exploratory and check the source imagery before drawing conclusions.

## Run locally on Windows

Use PowerShell with Git, Python and Node.js with npm installed. The following commands set up a local development environment. The repository includes a [training dependency list](finetune/requirements.txt) but no locked Python environment for the full application.

```powershell
git clone https://github.com/Lakshya-Khanna-1/SATQUERY.git
cd SATQUERY
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r finetune/requirements.txt
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn python-multipart requests langgraph python-dotenv pillow numpy reportlab rasterio pyproj pystac-client opencv-python ultralytics
npm ci --prefix frontend
```

### Configure models and external services

- **Gemini** — To enable Gemini requests, copy [`.env.example`](.env.example) to `.env` in the repository root and set `GEMINI_API_KEY`. Keep the key private. Gemini requests can include the question and image data. Map and historical imagery requests also require network access.
- **Specialists A and B** — Both loaders look for the Qwen2.5-VL base model in `models/base/specialist_a_base/` and their respective adapter weights in `models/adapters/specialist_a/` and `models/adapters/specialist_b/`. The repository omits the weights. Check the service logs for successful loading or fallback processing.
- **Specialist C** — The fusion service expects `models/specialist_c/specialist_c.pt`. Without this checkpoint it starts with an untrained model. Check `checkpoint_exists` at [the fusion health endpoint](http://127.0.0.1:8003/health) before using its predictions.

### Start and verify

From the repository root, run the [launcher](start_satquery.py).

```powershell
.\.venv\Scripts\python.exe start_satquery.py
```

Open [SatQuery](http://localhost:3010) and check [orchestrator health](http://127.0.0.1:8000/health). A healthy API confirms that the server is responding. Model readiness requires the additional checks above.

To try the API directly, open [FastAPI docs](http://127.0.0.1:8000/docs) and expand `POST /query`. Supply a `query`, an `images` array containing one or two base64-encoded images, and an `analysis_mode` of `quick` or `deep`. Inspect `task_type` and `execution_trace` to see how the request was handled.

## Team

We developed SatQuery together in shared working sessions. The team made design decisions and implemented features collectively.
