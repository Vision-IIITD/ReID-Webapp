import os
import shutil
import time

import jwt
from dotenv import load_dotenv

from fastapi import FastAPI, Request, Response
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from Common.db.initialize_database import initialize_database
from Common.shared_utils import logger, DB_CONFIG, UPLOAD_DIR, REID_UPLOAD_DIR
from Common.api.auth import router as auth_router, renew_access_token, SECRET_KEY, ALGORITHM

from ReID.api.reid import router as reid_router

load_dotenv()

app = FastAPI()

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3012",
    "http://127.0.0.1:3012"
]

def _request_user(request: Request):
    """User id from the login cookie, for the request log line; '-' when there is none or it is not valid."""
    token = request.cookies.get("access_token")
    if not token:
        return "-"
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM]).get("sub", "-")
    except jwt.PyJWTError:
        return "-"


class CustomCORSMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = Response("Internal server error", status_code=500)
        started = time.monotonic()
        
        try:
            # Handle preflight (OPTIONS) requests
            if request.method == "OPTIONS":
                response = Response(status_code=200)
            else:
                response = await call_next(request)
        except Exception as e:
            # An error no route handled: without this line the 500 would leave no trace in the log
            logger.error(f"Unhandled error in {request.method} {request.url.path}: {e}", exc_info=True)
            response = JSONResponse({"detail": "Internal server error"}, status_code=500)

        # One line per request: who, what, the answer, and how long the server took. Image requests
        # (hundreds per page) and preflights are left out. For a download the time is until the answer
        # starts, not until its last byte.
        if request.method != "OPTIONS" and not request.url.path.startswith("/reid/images/"):
            logger.info(f"user={_request_user(request)} {request.method} {request.url.path} -> "
                        f"{response.status_code} in {(time.monotonic() - started) * 1000:.0f} ms")
        
        origin = request.headers.get('origin')
        if origin:
            response.headers['Access-Control-Allow-Origin'] = origin
            response.headers['Access-Control-Allow-Credentials'] = 'true'
            response.headers['Vary'] = 'Origin'  # Ensures caches differentiate based on Origin
            response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
            response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
            response.headers['Access-Control-Expose-Headers'] = '*' 
        
        return response

app.add_middleware(BaseHTTPMiddleware, dispatch=renew_access_token)   # sliding login expiry
app.add_middleware(CustomCORSMiddleware)                              # added last = outermost

def _log_startup_summary():
    """What this server runs on, for reading a log without access to the machine. In-process calls
    only (no shell command, nothing that needs a privilege). Every part is best-effort: a value that
    cannot be read is logged as unavailable and startup goes on."""
    logger.info(f"Database: {DB_CONFIG['dbname']} on {DB_CONFIG['host']}:{DB_CONFIG['port']}")
    for name, path in (("UPLOAD_DIR", UPLOAD_DIR), ("REID_UPLOAD_DIR", REID_UPLOAD_DIR)):
        try:
            probe = path
            while probe and not os.path.exists(probe):      # the folder may not exist before the first session
                probe = os.path.dirname(probe)
            usage = shutil.disk_usage(probe)
            logger.info(f"{name}: {path}, free {usage.free / 1e9:.1f} GB of {usage.total / 1e9:.1f} GB")
        except Exception as e:
            logger.warning(f"{name}: {path}, free space unavailable ({e})")
    weights = os.getenv("MIEWID_WEIGHTS_PATH")
    if weights:
        logger.info(f"MiewID weights: {weights} ({'found' if os.path.exists(weights) else 'MISSING'})")
    else:
        logger.info("MiewID weights: MIEWID_WEIGHTS_PATH not set, stock model")
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            logger.info(f"GPU: {props.name}, {props.total_memory / 1e9:.1f} GB, torch {torch.__version__}")
        else:
            logger.warning(f"GPU: none available to torch {torch.__version__}; processing will run on the CPU")
    except Exception as e:
        logger.warning(f"GPU: unavailable ({e})")


@app.on_event("startup")
async def startup_event():
    logger.info("Checking database configuration...")
    try:
        if not initialize_database():
            raise Exception("Failed to initialize database")
        logger.info("Database configuration verified successfully")
    except Exception as e:
        logger.error(f"Initialization error: {e}")
        raise RuntimeError("Could not initialize application")

    try:
        _log_startup_summary()
    except Exception as e:
        logger.warning(f"Startup summary failed: {e}")


# Auth router
app.include_router(auth_router, prefix="/auth", tags=["auth"])

# ReID routers (always included)
app.include_router(reid_router, prefix="/reid")
logger.info("ReID routers included")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="debug")