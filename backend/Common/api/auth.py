import re
import datetime
import os
import time
import jwt
from fastapi import APIRouter, HTTPException, Depends, Response, Request, Form
from fastapi.security import OAuth2PasswordRequestForm
from starlette.status import HTTP_401_UNAUTHORIZED
from Common.shared_utils import logger, get_db_connection
import bcrypt
from typing import Optional

router = APIRouter()
SECRET_KEY = os.getenv("JWT_SECRET_KEY")
if not SECRET_KEY:
    raise Exception("JWT_SECRET_KEY not found in environment variables.")

ALGORITHM = "HS256"
# Sliding expiry: a login lasts this long after the last activity (renewed by renew_access_token below).
ACCESS_TOKEN_EXPIRE_DAYS = int(os.getenv("ACCESS_TOKEN_EXPIRE_DAYS", "30"))
ACCESS_TOKEN_LIFETIME = datetime.timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS)

def create_access_token(data: dict, expires_delta: datetime.timedelta = None):
    to_encode = data.copy()
    to_encode.update({"exp": datetime.datetime.utcnow() + (expires_delta or ACCESS_TOKEN_LIFETIME)})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def set_access_cookie(response, token: str):
    """One place for the cookie attributes. max_age makes it survive browser restarts."""
    response.set_cookie(key="access_token", value=token, httponly=True, secure=False, samesite="lax", path="/",
                        max_age=int(ACCESS_TOKEN_LIFETIME.total_seconds()))


async def renew_access_token(request: Request, call_next):
    """Middleware: once a valid token is past half its lifetime, re-issue it with the response."""
    response = await call_next(request)
    token = request.cookies.get("access_token")
    if not token or request.url.path.endswith("/auth/logout"):
        return response
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        return response
    if payload["exp"] - time.time() < ACCESS_TOKEN_LIFETIME.total_seconds() / 2:
        payload.pop("exp")
        set_access_cookie(response, create_access_token(payload))
    return response

@router.post("/token")
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
):
    username = form_data.username
    password = form_data.password

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, password_hash FROM users WHERE username = %s",
                    (username,)
                )
                row = cur.fetchone()
                if not row:
                    raise HTTPException(status_code=HTTP_401_UNAUTHORIZED, detail="Incorrect username or password")
                user_id, hashed_password = row
                if not bcrypt.checkpw(password.encode('utf-8'), hashed_password.encode('utf-8')):
                    raise HTTPException(status_code=HTTP_401_UNAUTHORIZED, detail="Incorrect username or password")
                access_token_data = {"sub": str(user_id)}
                access_token = create_access_token(data=access_token_data)
                response = Response(content="Login successful")
                set_access_cookie(response, access_token)
                return response
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def get_current_user(
    request: Request
):
    token = request.cookies.get("access_token")
    if token is None:
        raise HTTPException(status_code=HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=HTTP_401_UNAUTHORIZED, detail="Invalid token")
        return int(user_id)
    except jwt.PyJWTError as e:
        logger.error(f"JWT error: {e}")
        raise HTTPException(status_code=HTTP_401_UNAUTHORIZED, detail="Invalid token")

@router.post("/logout")
async def logout(
    request: Request,
    user_id: int = Depends(get_current_user)
):
    response = Response(status_code=204)
    response.delete_cookie("access_token", path="/")
    return response

@router.get("/protected")
async def protected(
    user_id: int = Depends(get_current_user)
):
    return {"message": f"Hello user {user_id}"}

@router.post("/signup")
async def signup(
    username: str = Form(...),
    email: Optional[str] = Form(None),
    password: str = Form(...),
):
    username_regex = re.compile(r'^[A-Za-z0-9_]{3,20}$')
    if not username_regex.fullmatch(username):
        raise HTTPException(
            status_code=400,
            detail="Username must be 3-20 characters and contain only letters, numbers, and underscores."
        )

    if len(password) < 8 or len(password) > 20:
        raise HTTPException(status_code=400, detail="Password must be between 8 and 20 characters.")

    try:
        hashed_password = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    except Exception as e:
        logger.error(f"Password hashing failed: {e}")
        raise HTTPException(status_code=500, detail="Error processing password.")

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO users (email, username, password_hash, is_guest) VALUES (%s, %s, %s, %s) RETURNING id",
                    (email, username, hashed_password, False)
                )
                new_user_id = cur.fetchone()[0]
                conn.commit()
    except Exception as e:
        logger.error(f"Signup error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during signup.")

    return {"message": "Signup successful. Please login."}
