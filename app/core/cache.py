# app/core/cache.py
# Responsibility: Read from and write to Redis.
# Cache key = MD5 hash of the raw user query.
# Cached value = full FinalResponse JSON.

import hashlib
import json
import redis as redis_lib
from app.core.config import settings


def get_redis_client(host: str, port: int):
    """
    Create and return a Redis client.
    Called once at startup, stored in app.state.redis_client.
    Returns None if REDIS_ENABLED=false — all cache functions
    handle None client gracefully.

    Args:
        host: Redis host
        port: Redis port

    Returns:
        redis.Redis instance or None
    """
    if not settings.redis_enabled:
        print("[cache] Redis disabled — cache layer skipped.")
        return None

    try:
        client = redis_lib.Redis(
            host=host,
            port=port,
            decode_responses=True,
        )
        client.ping()   # verify connection
        print(f"[cache] Redis connected at {host}:{port}")
        return client
    except Exception as e:
        print(f"[cache] WARNING — Redis connection failed: {e}. Cache disabled.")
        return None


def get_cached_response(raw_query: str, redis_client) -> dict | None:
    """
    Look up a cached response for this query.

    Args:
        raw_query:    original user query string
        redis_client: Redis client or None

    Returns:
        FinalResponse dict if cache hit, None if miss or disabled
    """
    if redis_client is None:
        return None

    try:
        key   = _make_cache_key(raw_query)
        value = redis_client.get(key)
        if value:
            print(f"[cache] HIT for query: '{raw_query[:50]}'")
            return json.loads(value)
        print(f"[cache] MISS for query: '{raw_query[:50]}'")
        return None
    except Exception as e:
        print(f"[cache] WARNING — get failed: {e}")
        return None


def cache_response(raw_query: str, response: dict, redis_client, ttl: int) -> None:
    """
    Store a FinalResponse in Redis under the query's hash key.

    Args:
        raw_query:    original user query string
        response:     FinalResponse dict to cache
        redis_client: Redis client or None
        ttl:          time-to-live in seconds
    """
    if redis_client is None:
        return

    try:
        key   = _make_cache_key(raw_query)
        value = json.dumps(response)
        redis_client.setex(key, ttl, value)
        print(f"[cache] Stored response for: '{raw_query[:50]}' (TTL={ttl}s)")
    except Exception as e:
        print(f"[cache] WARNING — set failed: {e}")


def _make_cache_key(raw_query: str) -> str:
    """
    Generate a stable cache key from the query string.
    Normalises to lowercase + stripped before hashing.

    Args:
        raw_query: user query string

    Returns:
        "rag:<md5_hex>" string
    """
    normalised = raw_query.strip().lower()
    md5        = hashlib.md5(normalised.encode()).hexdigest()
    return f"rag:{md5}"


def invalidate_all(redis_client) -> int:
    """
    Flush all RAG cache keys (prefix "rag:").
    Called when new documents are uploaded so stale answers are cleared.

    Args:
        redis_client: Redis client or None

    Returns:
        number of keys deleted
    """
    if redis_client is None:
        return 0

    try:
        keys    = redis_client.keys("rag:*")
        deleted = 0
        if keys:
            deleted = redis_client.delete(*keys)
        print(f"[cache] Invalidated {deleted} cached responses.")
        return deleted
    except Exception as e:
        print(f"[cache] WARNING — invalidate failed: {e}")
        return 0