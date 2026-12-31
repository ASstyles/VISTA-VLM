# VISTA-VLM V8.2 FastAPI & Studio Upgrades

- **FastAPI (`8.2.0`):** Added `/research/metrics` endpoint serving live verified JSON artifacts directly from `experiments/v8_2/`. Updated `/tracks` to expose all 4 tracks (`VISTA-Memory`, `VISTA-Full`, `VISTA-Verify`, `VISTA-Edge`).
- **Studio (`V8.2 Industrial Studio`):** Added `LiveV82ResearchPanel.tsx` rendering live metrics and latency cards from `/research/metrics` with zero fabricated offline placeholders.
