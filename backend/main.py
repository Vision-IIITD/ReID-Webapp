from dotenv import load_dotenv

from fastapi import FastAPI, Request, Response
from starlette.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from Common.db.initialize_database import initialize_database
from Common.shared_utils import logger
from Common.api.auth import router as auth_router, renew_access_token
from Common.api.admin import router as admin_router

from ReID.api.reid import router as reid_router

load_dotenv()

app = FastAPI()

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:3012",
    "http://127.0.0.1:3012"
]

class CustomCORSMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = Response("Internal server error", status_code=500)
        
        try:
            # Handle preflight (OPTIONS) requests
            if request.method == "OPTIONS":
                response = Response(status_code=200)
            else:
                response = await call_next(request)
        except Exception as e:
            response = JSONResponse({"detail": "Internal server error"}, status_code=500)
        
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


# Common routers (always included)
app.include_router(auth_router, prefix="/auth", tags=["auth"])
app.include_router(admin_router)

# ReID routers (always included)
app.include_router(reid_router, prefix="/reid")
logger.info("ReID routers included")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="debug")