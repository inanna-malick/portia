"""Bound replay bytes independently from the number of retained retry identities."""
from concurrent.futures import Future
from hashlib import sha256
import json

from cachetools import LRUCache, TTLCache


class RetryCapacityError(RuntimeError):
    pass


class ReplyExpiredError(RuntimeError):
    pass


class RetryReplies:
    def __init__(self, *, max_keys=262144, max_bytes=32 * 1024 * 1024, ttl=600):
        self.identities = TTLCache(maxsize=max_keys, ttl=ttl)
        self.bodies = LRUCache(maxsize=max_bytes, getsizeof=len)

    @staticmethod
    def identity(key):
        return sha256(key.encode()).digest()

    @staticmethod
    def encode(code, reply) -> bytes:
        return json.dumps((code, reply), separators=(",", ":"), allow_nan=False).encode()

    def lookup(self, key, fingerprint):
        identity = self.identity(key)
        recorded = self.identities.get(identity)
        if recorded is None:
            return None
        if recorded != fingerprint:
            raise ValueError("Idempotency key already bound to a different request")
        wire = self.bodies.get(identity)
        if wire is None:
            raise ReplyExpiredError("request already completed and its response is no longer retained")
        code, reply = json.loads(wire)
        future = Future()
        future.set_result((code, reply))
        return future

    def reserve(self, pending_count):
        if len(self.identities) + pending_count >= self.identities.maxsize:
            raise RetryCapacityError("retry identity window is full")

    def record(self, key, fingerprint, code, reply, *, wire=None):
        if wire is None:
            wire = self.encode(code, reply)
        identity = self.identity(key)
        self.identities[identity] = fingerprint
        # A reused UUID after its retry window may have an older body in the LRU.
        self.bodies.pop(identity, None)
        if len(wire) <= self.bodies.maxsize:
            self.bodies[identity] = wire

    def clear(self):
        self.identities.clear()
        self.bodies.clear()
