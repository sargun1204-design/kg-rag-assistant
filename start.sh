#!/bin/sh
# Starts the FastAPI backend (internal port 8000) and the Streamlit UI (public port 7860).
set -e
uvicorn app.api:app --host 0.0.0.0 --port 8000 &
export API_URL=http://localhost:8000
# wait for the backend to load the index
for i in $(seq 1 60); do
  curl -sf http://localhost:8000/health > /dev/null && break
  sleep 1
done
exec streamlit run frontend/streamlit_app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false
