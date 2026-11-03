# Wildlife Re-Identification Webapp

Web app for re-identifying individual animals (built for tigers) in camera-trap photos.
Upload a set of images; the backend detects animals (MegaDetector V6), extracts
re-identification features (MiewID), classifies the flank (left/right) and either
matches query images against a gallery or clusters them into individuals. Users review
the results and give feedback; clustering is refined from that feedback.

- `backend/` FastAPI + PostgreSQL (pgvector), GPU inference with PyTorch
- `frontend/` React (Create React App dev server)

## Model weights

| Model | Source | Where |
|---|---|---|
| MegaDetector MDV6 | downloaded by PytorchWildlife on first use | `$TORCH_HOME/hub/checkpoints/` |
| MiewID (`conservationxlabs/miewid-msv3`) | Hugging Face, plus its timm backbone | `$HF_HOME` |
| MiewID finetuned checkpoint | Docker: downloaded at image build (`backend/Dockerfile`); local: copy it yourself | `backend/ReID/model_files/bin/model_best.bin`, path in `MIEWID_WEIGHTS_PATH` |
| Flank classifier | Docker: downloaded at image build; local: copy it yourself | `backend/ReID/model_files/pth/tiger_flank_classifier.pth` |

`backend/ReID/model_files/` is gitignored. The first start needs internet for the downloads.

## Configuration

Copy the templates and fill in the values:

```bash
cp backend/.env.example backend/.env
cp frontend/.env.development.example frontend/.env.development
```

- `backend/.env`: database connection, `JWT_SECRET_KEY`, `UPLOAD_DIR`, `REID_UPLOAD_DIR`,
  `MIEWID_WEIGHTS_PATH`, and the admin seed (`CREATE_DEFAULT_ADMIN`,
  `DEFAULT_ADMIN_USERNAME`, `DEFAULT_ADMIN_PASSWORD`).
- `frontend/.env.development`: `REACT_APP_API_BASE_URL` (the backend URL as the browser
  reaches it, same host as the frontend so the login cookie is sent) and `PORT`.

The backend creates the database `DB_NAME`, its tables and the species list on first start.
With `CREATE_DEFAULT_ADMIN=true` it also creates that user once; other users sign up on
the login page.

## Run with Docker (recommended)

```bash
echo "POSTGRES_PASSWORD=<same as DB_PASSWORD in backend/.env>" > .env
docker compose build
docker compose up -d
docker compose logs -f backend
```

For Docker, `backend/.env` needs `DB_HOST=db`, `REID_UPLOAD_DIR=/app/reid_uploads` and
`MIEWID_WEIGHTS_PATH=/app/ReID/model_files/bin/model_best.bin`. An NVIDIA GPU with the
NVIDIA container runtime is required. The web UI listens on `FRONTEND_PORT` (default 3000),
the API on 8000.

## Run locally

Requirements: Linux (or WSL2), NVIDIA driver, conda, Node 18, PostgreSQL 16 with pgvector.

Database (Docker, only the `db` service):

```bash
docker compose up -d db
```

Backend (Python 3.10):

```bash
conda create -y -n reid python=3.10
conda activate reid
cd backend
pip install -r latest_virtenv_requirements.txt \
    torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118
pip install --no-deps pytorchwildlife==1.2.3
pip check
uvicorn main:app --host 0.0.0.0 --port 8000
```

Every package is pinned in `latest_virtenv_requirements.txt`; PytorchWildlife is installed
with `--no-deps` because all its dependencies are already in that file.
`REID_UPLOAD_DIR` is used as given (a relative path resolves against the directory you start
uvicorn from); `UPLOAD_DIR` is resolved under `backend/`.

Frontend:

```bash
cd frontend
npm ci
npm start
```

Open `http://<machine-ip>:<PORT>` in the browser.

## Repository layout

```
backend/
  main.py                FastAPI app: auth + ReID routers, DB init on startup
  Common/                auth, DB schema/initialisation, shared settings
  ReID/                  ReID API, model wrappers, clustering
frontend/
  src/Common/            login, sign-up, header, API client
  src/ReID/              landing page and results (matching / clustering) pages
docker-compose.yml       db (pgvector) + backend (GPU) + frontend
```
