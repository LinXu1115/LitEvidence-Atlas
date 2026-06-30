import logging
import os  # noqa: I001
from functools import lru_cache
from typing import Any

import jwt
from fastapi import Header, HTTPException
from jwt import PyJWKClient

logger = logging.getLogger("litkb.auth")

# 老项目:HS256 + 共享密钥(Settings → API → JWT Secret)
SUPABASE_JWT_SECRET = os.getenv("SUPABASE_JWT_SECRET")
# 新项目:非对称密钥(ES256/RS256),用 JWKS 公钥验证,需要 SUPABASE_URL
SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
# Supabase 默认受众是 "authenticated";如有特殊配置可用环境变量覆盖
SUPABASE_JWT_AUD = os.getenv("SUPABASE_JWT_AUD", "authenticated")

_ASYMMETRIC_ALGS = ["ES256", "RS256", "EdDSA"]


@lru_cache(maxsize=1)
def _jwks_client() -> PyJWKClient | None:
    if not SUPABASE_URL:
        return None
    headers = {"apikey": SUPABASE_SERVICE_ROLE_KEY} if SUPABASE_SERVICE_ROLE_KEY else None
    return PyJWKClient(
        f"{SUPABASE_URL}/auth/v1/.well-known/jwks.json",
        cache_keys=True,
        headers=headers,
    )


def _decode(token: str) -> dict[str, Any]:
    alg = jwt.get_unverified_header(token).get("alg", "")
    if alg == "HS256":
        if not SUPABASE_JWT_SECRET:
            raise HTTPException(status_code=500, detail="SUPABASE_JWT_SECRET is not configured")
        return jwt.decode(
            token,
            SUPABASE_JWT_SECRET,
            algorithms=["HS256"],
            audience=SUPABASE_JWT_AUD,
        )
    # 非对称(新版 Supabase 签名密钥)→ 用 JWKS 公钥验证
    client = _jwks_client()
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="SUPABASE_URL is required to verify asymmetric (ES256) tokens",
        )
    signing_key = client.get_signing_key_from_jwt(token)
    return jwt.decode(
        token,
        signing_key.key,
        algorithms=_ASYMMETRIC_ALGS,
        audience=SUPABASE_JWT_AUD,
    )


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if os.getenv("LITKB_LOCAL_AUTH", "0") == "1":
        return {
            "sub": "local-user",
            "email": "local@litkb.local",
            "role": "local",
            "aud": SUPABASE_JWT_AUD,
        }
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing authorization token")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        return _decode(token)
    except HTTPException:
        raise
    except Exception as exc:
        try:
            alg = jwt.get_unverified_header(token).get("alg", "?")
        except Exception:  # noqa: BLE001
            alg = "?"
        logger.warning(
            "JWT verification failed: alg=%s %s: %s",
            alg,
            type(exc).__name__,
            exc,
        )
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc


def current_user_id(user: dict[str, Any]) -> str:
    user_id = user.get("sub")
    if not isinstance(user_id, str) or not user_id:
        raise HTTPException(status_code=401, detail="Invalid token subject")
    return user_id
