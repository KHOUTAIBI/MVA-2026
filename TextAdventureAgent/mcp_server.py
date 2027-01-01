"""MCP tools for interacting with a user-supplied story through Jericho."""

from __future__ import annotations

import json
import os
import signal
import sys
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from typing import Any

from adapter import TextAdventureEnv
from fastmcp import FastMCP

# Timeout Protection (SIGALRM) — ONLY reliable way to interrupt C calls


class JerichoTimeout(Exception):
    pass


@contextmanager
def safe_timeout(seconds: int):
    """Timeout using SIGALRM (Unix only). Must run in main thread."""

    def _handler(signum, frame):
        raise JerichoTimeout(f"Timeout after {seconds}s")

    try:
        old = signal.signal(signal.SIGALRM, _handler)
    except (ValueError, OSError, AttributeError):
        # FastMCP may call synchronous tools on a worker thread.
        yield
        return
    try:
        signal.alarm(int(seconds))
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


GAME_NAME = "zork1"
mcp = FastMCP("Jericho MCP Server")

# Game State


class JerichoGameState:
    MOVE_ACTIONS = {
        "north",
        "south",
        "east",
        "west",
        "up",
        "down",
        "enter",
        "exit",
        "in",
        "out",
        "northeast",
        "northwest",
        "southeast",
        "southwest",
        "n",
        "s",
        "e",
        "w",
        "u",
        "d",
        "ne",
        "nw",
        "se",
        "sw",
    }

    DIR_CANONICAL = {
        "n": "north",
        "s": "south",
        "e": "east",
        "w": "west",
        "u": "up",
        "d": "down",
        "ne": "northeast",
        "nw": "northwest",
        "se": "southeast",
        "sw": "southwest",
    }

    DEATH_PHRASES = [
        "you have died",
        "you are dead",
        "have been killed",
        "eaten by a grue",
        "devoured",
        "do you want to restart",
        "game over",
    ]

    def __init__(self, game: str):
        self.game_name = game
        self.env = TextAdventureEnv(os.environ["JERICHO_STORY"])
        self.state = self.env.reset()

        self.history = deque(maxlen=100)
        self.state_visits = Counter()
        self.last_hash: str | None = None

        self._valid_actions_cache: list[str] | None = None
        self._cache_hash: str | None = None

        self.explored_dirs = defaultdict(set)
        self.room_names = {}
        self.room_graph = defaultdict(dict)
        self.taken_items = set()
        self.death_count = 0

        # last-good snapshot (for crash recovery)
        self._last_good_blob: Any = None

        h = self._get_hash_safe()
        if h:
            self.last_hash = h
            self.state_visits[h] += 1

    # Safe Jericho Access

    def _jericho_env(self):
        inner = self.env
        for _ in range(10):
            if hasattr(inner, "get_world_state_hash"):
                return inner
            if hasattr(inner, "env"):
                inner = inner.env
            else:
                break
        return inner

    def _get_hash_safe(self) -> str | None:
        jericho = self._jericho_env()
        if hasattr(jericho, "get_world_state_hash"):
            try:
                hv = jericho.get_world_state_hash()
                return str(hv) if hv is not None else None
            except Exception:
                return None
        return None

    def _get_location_safe(self) -> dict | None:
        jericho = self._jericho_env()
        if hasattr(jericho, "get_player_location"):
            try:
                loc = jericho.get_player_location()
                if loc:
                    return {
                        "name": str(loc.name) if hasattr(loc, "name") else str(loc),
                        "num": int(loc.num) if hasattr(loc, "num") else -1,
                    }
            except Exception:
                return None
        return None

    def _get_max_score_safe(self) -> int:
        jericho = self._jericho_env()
        if hasattr(jericho, "get_max_score"):
            try:
                ms = jericho.get_max_score()
                if ms and int(ms) > 0:
                    return int(ms)
            except Exception:
                pass
        return 350

    def _is_death(self, obs: str) -> bool:
        lo = (obs or "").lower()
        return any(p in lo for p in self.DEATH_PHRASES)

    # Save/Load blobs (crash recovery)

    def get_state_blob(self):
        jericho = self._jericho_env()
        if hasattr(jericho, "get_state"):
            try:
                return jericho.get_state()
            except Exception:
                return None
        return None

    def set_state_blob(self, blob) -> bool:
        jericho = self._jericho_env()
        if hasattr(jericho, "set_state"):
            try:
                jericho.set_state(blob)
                # refresh observation
                try:
                    with safe_timeout(10):
                        self.state = self.env.step("look")
                except Exception:
                    pass
                self._valid_actions_cache = None
                self._cache_hash = None
                return True
            except Exception:
                return False
        return False

    def _hard_reset_env(self):
        """Recreate env completely (last resort)."""
        self.env = TextAdventureEnv(os.environ["JERICHO_STORY"])
        self.state = self.env.reset()
        self._valid_actions_cache = None
        self._cache_hash = None
        self.last_hash = self._get_hash_safe()
        if self.last_hash:
            self.state_visits[self.last_hash] += 1

    # Take Action (protected)

    def take_action(self, action: str) -> tuple[str, bool, str]:
        """
        Execute action safely.
        Returns: (observation, halted, error_message)
        """
        action_lower = (action or "").lower().strip()
        prev_hash = self._get_hash_safe()
        prev_loc = self._get_location_safe()

        is_move = action_lower in self.MOVE_ACTIONS or action_lower in self.DIR_CANONICAL

        # save last-good snapshot BEFORE action (if supported)
        blob = self.get_state_blob()
        if blob is not None:
            self._last_good_blob = blob

        try:
            with safe_timeout(10):
                self.state = self.env.step(action)
        except JerichoTimeout as e:
            restored = False
            if self._last_good_blob is not None:
                restored = self.set_state_blob(self._last_good_blob)
            if not restored:
                self._hard_reset_env()
            obs = f"Emulator halted due to timeout on action '{action}'."
            self.history.append((action, obs))
            return obs, True, str(e)
        except Exception as e:
            restored = False
            if self._last_good_blob is not None:
                restored = self.set_state_blob(self._last_good_blob)
            if not restored:
                self._hard_reset_env()
            obs = f"Emulator halted due to runtime error on action '{action}'."
            self.history.append((action, obs))
            return obs, True, f"{type(e).__name__}: {e}"

        obs = getattr(self.state, "observation", "") or ""
        new_loc = self._get_location_safe()

        if self._is_death(obs):
            self.death_count += 1

        new_hash = self._get_hash_safe()
        if new_hash:
            self.state_visits[new_hash] += 1
            self.last_hash = new_hash

        if is_move and prev_loc and new_loc:
            prev_id = prev_loc.get("num", -1)
            new_id = new_loc.get("num", -1)
            canon = self.DIR_CANONICAL.get(action_lower, action_lower)

            if prev_id >= 0:
                self.explored_dirs[prev_id].add(canon)

            if prev_id >= 0 and new_id >= 0 and prev_id != new_id:
                self.room_graph[prev_id][canon] = new_id
                self.room_names[new_id] = new_loc.get("name", "Unknown")
                self.room_names[prev_id] = prev_loc.get("name", "Unknown")

        if action_lower.startswith(("take ", "get ")):
            obs_lower = obs.lower()
            if "taken" in obs_lower:
                item = action_lower.split(maxsplit=1)[-1] if " " in action_lower else ""
                if item:
                    self.taken_items.add(item)

        self.history.append((action, obs))

        # cache invalidation only if hash changed
        if new_hash != prev_hash:
            self._valid_actions_cache = None
            self._cache_hash = None

        return obs, False, ""

    # Valid Actions (protected, better caching)

    def valid_actions_list(self) -> list[str]:
        cur_hash = self._get_hash_safe()

        if self._valid_actions_cache is not None and self._cache_hash == cur_hash:
            return self._valid_actions_cache

        jericho = self._jericho_env()
        actions: list[str] = []

        if hasattr(jericho, "get_valid_actions"):
            try:
                with safe_timeout(10):
                    raw = jericho.get_valid_actions(
                        use_object_tree=True,
                        use_ctypes=False,  # avoids crashes
                        use_parallel=False,  # avoids hangs
                    )
                actions = [str(a).strip() for a in (raw or []) if str(a).strip()]
            except JerichoTimeout:
                print("[ERROR] get_valid_actions timed out", file=sys.stderr)
            except Exception as e:
                print(f"[ERROR] get_valid_actions crashed: {e}", file=sys.stderr)
        else:
            print("[ERROR] Game doesn't support get_valid_actions", file=sys.stderr)

        # IMPORTANT CHANGE:
        # - cache ONLY if non-empty (avoid "poisoning" the cache with empty results)
        if actions:
            self._valid_actions_cache = actions
            self._cache_hash = cur_hash
        else:
            self._valid_actions_cache = None
            self._cache_hash = None

        return actions

    def _fallback_actions(self) -> list[str]:
        """
        Conservative fallback actions:
        - includes directions and basic verbs that exist across many games
        """
        base = [
            "look",
            "inventory",
            "north",
            "south",
            "east",
            "west",
            "up",
            "down",
            "northeast",
            "northwest",
            "southeast",
            "southwest",
            "enter",
            "exit",
            "in",
            "out",
            "open door",
            "open",
            "close",
            "examine",
            "take",
            "drop",
        ]

        obs = getattr(self.state, "observation", "") or ""
        lo = obs.lower()

        # heuristic object mentions
        common = [
            "door",
            "bed",
            "clothes",
            "wallet",
            "keys",
            "sink",
            "mirror",
            "lamp",
            "lantern",
            "torch",
            "box",
            "chest",
            "lever",
            "switch",
            "button",
        ]
        for item in common:
            if item in lo:
                base += [
                    f"examine {item}",
                    f"open {item}",
                    f"close {item}",
                    f"take {item}",
                    f"use {item}",
                ]

        # dedupe keep order
        seen = set()
        out = []
        for a in base:
            if a not in seen:
                seen.add(a)
                out.append(a)
        return out

    # Status

    def full_status(self) -> dict:
        loc = self._get_location_safe()
        h = self._get_hash_safe()
        room_id = loc["num"] if loc else -1
        visits = int(self.state_visits[h]) if h else 0

        return {
            "game": self.game_name,
            "score": int(getattr(self.state, "score", 0)),
            "moves": int(getattr(self.state, "moves", 0)),
            "done": bool(getattr(self.state, "done", False)),
            "max_score": self._get_max_score_safe(),
            "location_name": loc["name"] if loc else None,
            "location_num": room_id,
            "current_hash": h,
            "is_loop": visits >= 2,
            "hash_visits": visits,
            "unique_states_visited": len(self.state_visits),
            "rooms_discovered": len(self.room_names),
            "death_count": self.death_count,
            "explored_exits": sorted(self.explored_dirs.get(room_id, set()))
            if room_id >= 0
            else [],
            "items_taken": sorted(self.taken_items),
        }


# Global Instance

_game: JerichoGameState | None = None
_state_store: dict[str, object] = {}


def get_game() -> JerichoGameState:
    global _game
    if _game is None:
        _game = JerichoGameState(GAME_NAME)
    return _game


# MCP Tools


@mcp.tool()
async def step(action: str) -> str:
    game = get_game()
    obs, halted, err = game.take_action(action)
    status = game.full_status()

    result = {
        "observation": obs or "",
        **status,
        "reward": int(getattr(game.state, "reward", 0) or 0),
        "halted": bool(halted),
    }
    if err:
        result["error"] = err
    if game._is_death(obs):
        result["death"] = True

    return json.dumps(result)


@mcp.tool()
async def valid_actions() -> str:
    actions = get_game().valid_actions_list()
    return json.dumps({"actions": actions, "count": len(actions)})


@mcp.tool()
async def valid_actions_fast() -> str:
    actions = get_game()._fallback_actions()
    return json.dumps({"actions": actions, "count": len(actions)})


@mcp.tool()
async def get_status() -> str:
    return json.dumps(get_game().full_status())


@mcp.tool()
async def save_state(name: str = "default") -> str:
    game = get_game()
    blob = game.get_state_blob()
    if blob is None:
        return json.dumps({"ok": False, "error": "Not supported"})
    _state_store[name] = blob
    return json.dumps({"ok": True, "name": name})


@mcp.tool()
async def load_state(name: str = "default") -> str:
    game = get_game()
    if name not in _state_store:
        return json.dumps(
            {"ok": False, "error": f"No state: {name}", "available": list(_state_store.keys())}
        )
    ok = game.set_state_blob(_state_store[name])
    return json.dumps({"ok": bool(ok), "name": name})


@mcp.tool()
async def list_saves() -> str:
    return json.dumps({"saves": list(_state_store.keys()), "count": len(_state_store)})


@mcp.tool()
async def get_observation() -> str:
    return getattr(get_game().state, "observation", "") or ""


@mcp.tool()
async def memory() -> str:
    game = get_game()
    recent = "\n".join(f"> {a}\n{o[:100]}" for a, o in list(game.history)[-5:]) or "(none)"

    status = game.full_status()

    return (
        f"Game: {status['game']}\n"
        f"Score: {status['score']}/{status['max_score']}\n"
        f"Moves: {status['moves']}\n"
        f"Location: {status.get('location_name') or 'Unknown'}\n"
        f"Loop: {status['is_loop']} (visits={status['hash_visits']})\n"
        f"Unique states: {status['unique_states_visited']}\n"
        f"Deaths: {status['death_count']}\n\n"
        f"Recent actions:\n{recent}\n\n"
        f"Current observation:\n{getattr(game.state, 'observation', '')}"
    )


if __name__ == "__main__":
    mcp.run()
