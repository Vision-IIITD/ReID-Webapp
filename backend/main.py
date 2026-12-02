import os
import shutil
import time

import jwt
from dotenv import load_dotenv

from fastapi import FastAPI, Request, Response
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from Common.db.initialize_database import initialize_database
from Common.shared_utils import logger, DB_CONFIG, UPLOAD_DIR, REID_UPLOAD_DIR, get_db_connection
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

_usernames = {}     # user id -> username, filled when a user is first seen; used by the request log line only


def _request_user(request: Request):
    """Who sent the request, for the request log line: "name(id)" from the login cookie, "-" when
    there is no valid login. The cookie carries only the id, so the name is read from the database
    once per user and kept in memory; if that fails, the line shows the id alone."""
    token = request.cookies.get("access_token")
    if not token:
        return "-"
    try:
        user_id = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM]).get("sub")
    except jwt.PyJWTError:
        return "-"
    if user_id is None:
        return "-"
    if user_id not in _usernames:
        try:
            conn = get_db_connection()
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT username FROM users WHERE id = %s", (int(user_id),))
                    row = cur.fetchone()
            finally:
                conn.close()
            if row:
                _usernames[user_id] = row[0]
        except Exception:
            pass
    name = _usernames.get(user_id)
    return f"{name}({user_id})" if name else str(user_id)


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


def _unstick_sessions():
    """Sessions a restart or crash left mid-job. Jobs run inside this process, so at startup nothing
    can still be running. A session at 'processing' that has clustering results goes back to
    'completed': an interrupted recluster stored nothing, because a round's rows go in with one commit.
    A session at 'processing' or 'uploading' without results goes to 'failed'. Only the status column
    is changed, and every session touched is logged. Assumes one server process (no --workers, and no
    second backend on the same database)."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE reid_sessions s SET processing_status = 'completed'
                WHERE s.processing_status = 'processing'
                  AND EXISTS (SELECT 1 FROM cluster_assignments ca WHERE ca.session_id = s.id)
                RETURNING s.id
            """)
            resumed = [row[0] for row in cur.fetchall()]
            # What is still at 'processing' now has no results
            cur.execute("""
                UPDATE reid_sessions SET processing_status = 'failed'
                WHERE processing_status IN ('processing', 'uploading')
                RETURNING id
            """)
            failed = [row[0] for row in cur.fetchall()]
        conn.commit()
    finally:
        conn.close()
    for session_id in resumed:
        logger.warning(f"Session {session_id} was left at 'processing' by a restart; it has results, set back to 'completed'")
    for session_id in failed:
        logger.warning(f"Session {session_id} was left mid-upload by a restart; it has no results, set to 'failed'")
    if not resumed and not failed:
        logger.info("No session was left mid-job by the last shutdown")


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

    try:
        _unstick_sessions()
    except Exception as e:
        logger.warning(f"Checking for sessions left mid-job failed: {e}")


# Auth router
app.include_router(auth_router, prefix="/auth", tags=["auth"])

# ReID routers (always included)
app.include_router(reid_router, prefix="/reid")
logger.info("ReID routers included")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="debug")