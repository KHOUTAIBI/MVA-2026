"""Location-aware action selection for the Jericho text adventure practical."""

import argparse
import asyncio
import json
import os
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import InferenceClient

LLM_MODEL = "Qwen/Qwen2.5-72B-Instruct"
LLM_CLIENT = None
TIMEOUT = 30

# UTILITIES


@dataclass
class GameConfig:
    name: str
    goal: str
    max_score: int
    key_objects: set[str]
    key_npcs: set[str]
    death_phrases: list[str]
    hints: list[str]

    def __init__(
        self,
        name: str,
        goal: str,
        max_score: int,
        key_objects: set[str] | None = None,
        key_npcs: set[str] | None = None,
        death_phrases: list[str] | None = None,
        hints: list[str] | None = None,
    ):
        self.name = name
        self.goal = goal
        self.max_score = max_score

        # IMPORTANT: do NOT use `x or default` here,
        # because empty sets/lists are falsy and would get replaced unintentionally.
        self.key_objects = {"lamp", "torch", "key"} if key_objects is None else set(key_objects)
        self.key_npcs = set() if key_npcs is None else set(key_npcs)

        self.death_phrases = (
            [
                "you have died",
                "you are dead",
                "game over",
                "you die.",
                "you die!",
                "you have been killed",
                "***you have died***",
                "eaten by a grue",
            ]
            if death_phrases is None
            else list(death_phrases)
        )

        self.hints = (
            ["Explore systematically", "Examine everything", "Track exits and locked doors"]
            if hints is None
            else list(hints)
        )


def safe_json(s: str) -> dict:
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s or "", re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {}


def trunc(s: str, n: int = 300) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + "…"


def call_llm(prompt: str, seed: int) -> str:
    if LLM_CLIENT is None:
        return ""
    try:
        resp = LLM_CLIENT.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=300,
            seed=seed,
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        print(f"Inference failed ({type(e).__name__}). Using the local fallback.")
        return ""


# 1. LOCATION TRACKER


class LocationTracker:
    def __init__(self):
        self.current_num: int = -1
        self.current_name: str = "?"
        self.visited: set[int] = set()

    def entered_new_location(self, num: int, name: str) -> bool:
        is_new = num not in self.visited and num >= 0
        if num >= 0:
            self.visited.add(num)
        self.current_num = num
        self.current_name = name
        return is_new


# 3. ACTION LOG PER LOCATION


@dataclass
class ActionOutcome:
    action: str
    summary: str
    score_delta: int


class LocationActionLog:
    def __init__(self):
        self.logs: dict[int, list[ActionOutcome]] = defaultdict(list)

    def record(self, loc: int, action: str, obs: str, delta: int):
        obs_l = obs.lower()
        if delta > 0:
            summary = f"+{delta}"
        elif any(f in obs_l for f in ["don't understand", "can't", "not possible"]):
            summary = "INVALID"
        elif "taken" in obs_l or "dropped" in obs_l:
            summary = "inventory"
        else:
            summary = trunc(obs, 40)

        self.logs[loc].append(ActionOutcome(action, summary, delta))

    def get_log(self, loc: int, n: int = 5) -> list[ActionOutcome]:
        return self.logs[loc][-n:]

    def tried(self, loc: int) -> set[str]:
        return {o.action.lower() for o in self.logs[loc]}


# 4. PROMISING ACTIONS TRACKER


class PromisingActions:
    def __init__(self):
        self.promising: dict[int, list[str]] = defaultdict(list)

    def add(self, loc: int, actions: list[str]):
        for a in actions:
            if a not in self.promising[loc]:
                self.promising[loc].append(a)

    def get(self, loc: int) -> list[str]:
        return self.promising[loc]


# 5. EXTRACT PROMISING ACTIONS FROM OBS


def extract_promising_actions(obs: str, valid: list[str], config: GameConfig) -> list[str]:
    obs_l = obs.lower()
    promising = []

    all_objects = config.key_objects | config.key_npcs
    found_objects = [obj for obj in all_objects if obj in obs_l]

    for noun in found_objects:
        for act in valid:
            act_l = act.lower()
            if noun not in act_l:
                continue
            if noun in config.key_npcs:
                if any(verb in act_l for verb in ["talk", "ask", "tell", "give", "show"]):
                    promising.insert(0, act)
                elif "examine" in act_l:
                    promising.append(act)
            else:
                if "examine" in act_l or "take" in act_l or "get" in act_l:
                    promising.insert(0, act)  # Prioritize examine/take for key objects
                elif any(
                    verb in act_l for verb in ["pull", "push", "press", "turn", "open", "use"]
                ):
                    promising.append(act)

    # Directions
    dirs = re.findall(r"\b(to|hiding in|from the|toward the|through the)\s+(\w+)", obs_l)
    for _, direction in dirs:
        if direction in [
            "north",
            "south",
            "east",
            "west",
            "northeast",
            "northwest",
            "southeast",
            "southwest",
            "up",
            "down",
        ]:
            for act in valid:
                if act.lower() == direction or act.lower().startswith(direction + " "):
                    promising.append(act)  # Append directions last unless goal-related

    seen = set()
    result = []
    for a in promising:
        if a.lower() not in seen:
            seen.add(a.lower())
            result.append(a)

    return result[:8]


# 6. EXPLORATION BIAS


class ExplorationBias:
    def __init__(self):
        self.turns: dict[int, int] = defaultdict(int)

    def update(self, loc: int):
        self.turns[loc] += 1

    def turns_here(self, loc: int) -> int:
        return self.turns[loc]

    def should_leave(
        self, loc: int, threshold: int = 8
    ) -> bool:  # Increased to 8 for deeper exploration
        return self.turns[loc] >= threshold


# LOOP DETECTOR


class LoopDetector:
    def __init__(self):
        self.history: deque = deque(maxlen=20)

    def add(self, action: str, loc: int):
        self.history.append((action.lower(), loc))

    def is_stuck(self) -> bool:
        if len(self.history) < 6:
            return False
        last_3 = list(self.history)[-3:]
        for i in range(len(self.history) - 6):
            if list(self.history)[i : i + 3] == last_3:
                return True
        actions = [a for a, _ in list(self.history)[-6:]]
        return Counter(actions).most_common(1)[0][1] >= 3


# AGENT


@dataclass
class RunResult:
    final_score: int
    max_score: int
    moves: int
    locations: int
    done: bool


class Agent:
    def __init__(self, game: str = "zork1"):
        self.game = game
        self.config = get_game_config(game)  # Initial, will sync with server

        self.score = 0
        self.max_score = self.config.max_score
        self.moves = 0
        self.done = False

        self.loc_tracker = LocationTracker()
        self.action_log = LocationActionLog()
        self.promising = PromisingActions()
        self.explore = ExplorationBias()
        self.loop = LoopDetector()
        self.death_locations: set[str] = set()

        self.inventory: list[str] = []
        self.checkpoint = "start"
        self.no_progress = 0

    def _text(self, resp) -> str:
        if hasattr(resp, "content") and resp.content:
            try:
                return resp.content[0].text or ""
            except Exception:
                pass
        return str(resp or "")

    async def _call(self, client, tool: str, args: dict) -> str:
        result = await asyncio.wait_for(client.call_tool(tool, args), timeout=TIMEOUT)
        return self._text(result)

    async def _step(self, client, action: str) -> dict:
        raw = await self._call(client, "step", {"action": action})
        return safe_json(raw) or {}

    async def _valid(self, client) -> list[str]:
        raw = await self._call(client, "valid_actions", {})
        data = safe_json(raw)
        return [str(a) for a in data.get("actions", []) if str(a).strip()] or []

    async def _save(self, client, name: str):
        await self._call(client, "save_state", {"name": name})

    async def _load(self, client, name: str) -> bool:
        raw = await self._call(client, "load_state", {"name": name})
        return bool(safe_json(raw).get("ok"))

    def _parse_inv(self, obs: str) -> list[str]:
        lines = (obs or "").splitlines()
        start = None
        for i, line in enumerate(lines):
            if "carrying" in line.lower():
                start = i + 1
                break
        if start is None:
            return []
        items = []
        for line in lines[start:]:
            t = line.strip().lstrip("-*• ").lower()
            if not t or len(t) > 50:
                break
            items.append(t)
        return items

    def _is_death(self, obs: str) -> bool:
        obs_l = obs.lower()
        for phrase in self.config.death_phrases:
            pattern = r"\b" + re.escape(phrase) + r"\b"
            if re.search(pattern, obs_l):
                return True
        return False

    def _build_prompt(self, obs: str, valid: list[str], step: int) -> str:
        loc = self.loc_tracker.current_num
        name = self.loc_tracker.current_name
        inv = ", ".join(self.inventory) or "empty"

        log = self.action_log.get_log(loc, 5)
        log_text = (
            "TRIED HERE:\n" + "\n".join(f"  {o.action} → {o.summary}" for o in log)
            if log
            else "TRIED HERE: (none)"
        )

        prom = self.promising.get(loc)
        prom_text = f"PROMISING: {', '.join(prom[:3])}" if prom else "PROMISING: (analyzing)"

        turns = self.explore.turns_here(loc)
        explore_warn = (
            f"\n️ EXPLORE! Been here {turns} turns - time to leave!\n"
            if self.explore.should_leave(loc)
            else ""
        )

        tried = self.action_log.tried(loc)
        untried = [a for a in valid if a.lower() not in tried]
        tried_acts = [a for a in valid if a.lower() in tried]
        display = untried[:15] + tried_acts[:5]

        acts_text = "\n".join(
            f"  {i + 1}. {a}{' ✓' if a.lower() in tried else ''}" for i, a in enumerate(display)
        )

        stuck = "️ LOOP! Try something new!\n" if self.loop.is_stuck() else ""
        danger = (
            f"\n☠️ RISKY ZONES (you died here before): {', '.join(self.death_locations)}\n"
            if self.death_locations
            else ""
        )
        hints_text = ""
        if self.score == 0 and step > 5:  # Show hints earlier
            hints_text = "\nHINTS:\n" + "\n".join(f"  • {h}" for h in self.config.hints[:2])

        goal = self.config.goal

        return f"""━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GAME: {self.config.name.upper()}
GOAL: {goal}  # ALWAYS PRIORITIZE THIS GOAL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STATE: Score {self.score}/{self.max_score} | {name} | Inv: {inv} | Turns here: {turns}
OBS: {trunc(obs, 350)}
{log_text}
{prom_text}
{explore_warn}{danger}{stuck}{hints_text}
ACTIONS (✓=tried):
{acts_text}

RULES:
- YOU ARE PLAYING {self.config.name.upper()}
- MAIN GOAL: {goal} - Every action MUST progress towards this
- Prefer PROMISING actions first, especially if related to goal
- Avoid RISKY ZONES unless you have a strong reason (e.g. a new item/info that might help you survive). If you must enter, be cautious.
- Avoid actions marked ✓ that previously failed
- If been here 8+ turns, LEAVE via a direction (north/south/east/west/etc.) unless untried goal actions
- Your ACTION must be the EXACT text from the ACTIONS list above
- Reply with one line, ACTION followed by a colon and the exact action text."""

    async def _choose(
        self, client, obs: str, valid: list[str], step: int, seed: int, verbose: bool
    ) -> str:
        prompt = self._build_prompt(obs, valid, step)
        response = call_llm(prompt, seed)

        match = re.search(r"^ACTION:\s*(.+)$", response, re.IGNORECASE | re.MULTILINE)
        action_text = match.group(1).strip().strip("[]") if match else None

        # Match extracted action text (case insensitive)
        if action_text:
            action_text_lower = action_text.lower()
            for a in valid:
                if a.lower() == action_text_lower:
                    return a

        # Prefer untried commands before recycling previous attempts.
        tried = self.action_log.tried(self.loc_tracker.current_num)
        valid = [a for a in valid if a.lower() not in tried] or valid
        current_loc = self.loc_tracker.current_num

        # 0. Goal-related actions (key objects/NPCs)
        goal_actions = []
        key_terms = self.config.key_objects | self.config.key_npcs
        for a in valid:
            a_lower = a.lower()
            if any(term.lower() in a_lower for term in key_terms):
                goal_actions.append(a)
        if goal_actions:
            return goal_actions[0]  # Pick first matching

        # 1. Promising actions
        prom = self.promising.get(current_loc)
        for p in prom:
            if p in valid:
                return p

        # 2. Untried directions when should leave
        directions_keywords = {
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
            "n",
            "s",
            "e",
            "w",
            "u",
            "d",
        }
        untried = [a for a in valid if a.lower() not in self.action_log.tried(current_loc)]

        if self.explore.should_leave(current_loc):
            for a in untried:
                a_lower = a.lower()
                if any(d in a_lower for d in directions_keywords):
                    return a

        # 3. Any untried non-meta action
        for a in untried:
            if a.lower() not in ("look", "inventory"):
                return a

        # Last resort
        for a in valid:
            if a.lower() not in ("look", "inventory"):
                return a
        return valid[0] if valid else "look"

    async def run(
        self,
        client,
        game: str = "zork1",
        max_steps: int = 120,
        seed: int = 42,
        verbose: bool = True,
    ) -> RunResult:

        r0 = await self._step(client, "look")
        obs = r0.get("observation", "")
        self.score = r0.get("score", 0)

        # Sync config with actual game from server
        actual_game = r0.get("game", game)
        self.config = get_game_config(actual_game)
        self.max_score = r0.get("max_score", self.config.max_score)

        loc_num = r0.get("location_num", -1)
        loc_name = r0.get("location_name", "?")
        self.loc_tracker.entered_new_location(loc_num, loc_name)

        ri = await self._step(client, "inventory")
        self.inventory = self._parse_inv(ri.get("observation", ""))

        await self._save(client, "start")

        for step in range(1, max_steps + 1):
            if self.done:
                break

            current_loc = self.loc_tracker.current_num
            current_name = self.loc_tracker.current_name

            valid = await self._valid(client)
            if not valid:
                valid = ["look", "north", "south", "east", "west", "northeast"]

            self.explore.update(current_loc)

            if verbose:
                print(f"\n{'─' * 60}")
                print(
                    f"Step {step} | {self.score}/{self.max_score} | {current_name} ({self.explore.turns_here(current_loc)}t)"
                )
                print(f"{'─' * 60}")

            action = await self._choose(client, obs, valid, step, seed + step, verbose)

            prev_score = self.score
            result = await self._step(client, action)
            new_obs = result.get("observation", "")
            self.score = result.get("score", self.score)
            self.max_score = result.get("max_score", self.max_score)
            self.moves = result.get("moves", self.moves)
            self.done = result.get("done", False)

            new_loc_num = result.get("location_num", -1)
            new_loc_name = result.get("location_name", "?")
            is_new = self.loc_tracker.entered_new_location(new_loc_num, new_loc_name)

            if is_new:
                prom = extract_promising_actions(new_obs, valid, self.config)
                self.promising.add(new_loc_num, prom)
                if verbose:
                    print(f"  New location {new_loc_name}")
                    if prom:
                        print(f"   {', '.join(prom[:3])}")

            delta = self.score - prev_score

            self.action_log.record(current_loc, action, new_obs, delta)
            self.loop.add(action, current_loc)

            if step % 5 == 0 or delta != 0:
                ri = await self._step(client, "inventory")
                self.inventory = self._parse_inv(ri.get("observation", ""))

            if result.get("death") in (True, 1) or self._is_death(new_obs):
                self.death_locations.add(new_loc_name)

                ok = await self._load(client, self.checkpoint)
                if not ok:
                    ok = await self._load(client, "start")

                if ok:
                    self.done = False
                    rr = await self._step(client, "look")
                    obs = rr.get("observation", "")
                    self.score = rr.get("score", self.score)
                    reset_loc = rr.get("location_num", -1)
                    reset_name = rr.get("location_name", "?")
                    self.loc_tracker.entered_new_location(reset_loc, reset_name)
                    self.no_progress = 0
                    if verbose:
                        print(f"   DEATH TRIGGERED BY: {new_obs[:200]}")
                    continue

            if delta > 0:
                self.no_progress = 0
                await self._save(client, f"score_{self.score}")
                self.checkpoint = f"score_{self.score}"
                if verbose:
                    print(f"   +{delta}")
            else:
                self.no_progress += 1

            if self.no_progress >= 50:
                ok = await self._load(client, self.checkpoint)
                if ok:
                    rr = await self._step(client, "look")
                    obs = rr.get("observation", "")
                    self.score = rr.get("score", self.score)
                    reset_loc = rr.get("location_num", -1)
                    reset_name = rr.get("location_name", "?")
                    self.loc_tracker.entered_new_location(reset_loc, reset_name)
                    self.no_progress = 0
                    if verbose:
                        print("   Reset")
                    continue

            obs = new_obs

            if verbose:
                print(f" {action}")
                print(f"  {trunc(new_obs, 180)}")

        return RunResult(
            final_score=self.score,
            max_score=self.max_score,
            moves=self.moves,
            locations=len(self.loc_tracker.visited),
            done=self.done,
        )


def normalize_game_key(game_name: str) -> str:
    s = game_name.lower().strip()

    # common punctuation/spacing variants
    s = s.replace(":", "").replace("'", "").replace('"', "")
    s = s.replace("-", "").replace("_", "").replace(" ", "")

    # aliases
    alias = {
        "anchor": "anchorhead",
        "905": "905",
        "905am": "905",
        "905a": "905",
        "nine05": "905",
        "zorkiu": "ztuu",
        "zorkundiscoveredunderground": "ztuu",
        "hitchhikersguide": "hhgg",
        "hitchhikersguidetothegalaxy": "hhgg",
        "spellbreaker": "spellbrkr",
    }
    return alias.get(s, s)


# Game configs

GAME_CONFIGS: dict[str, GameConfig] = {
    # Classic Infocom / well-known
    "zork1": GameConfig(
        "Zork I",
        goal=(
            "Recover the treasures scattered throughout the Great Underground Empire and "
            "secure them in the trophy case (the “collection” area). Survive hazards (darkness, "
            "monsters, traps), manage light sources, and finish with the treasures safely deposited."
        ),
        max_score=350,
        key_objects={"lamp", "sword", "trophy case", "egg", "rope", "bag"},
        key_npcs={"thief", "troll"},
        hints=[
            "Get a reliable light source early; darkness is a major threat.",
            "Treat the trophy case as your scoring/goal hub: deposit valuables regularly.",
            "Map areas carefully; mazes and one-way routes are common.",
            "If a hostile NPC steals items, prioritize recovery and safe storage.",
        ],
    ),
}


def get_game_config(game_name: str) -> GameConfig:
    """Get configuration for a game by (possibly messy) name."""
    key = normalize_game_key(game_name)
    if key in GAME_CONFIGS:
        return GAME_CONFIGS[key]

    # try a second pass: sometimes callers provide full display name
    # e.g. "Zork I" -> "zork1"
    reverse_map = {normalize_game_key(cfg.name): k for k, cfg in GAME_CONFIGS.items()}
    key2 = reverse_map.get(key)
    if key2 is not None:
        return GAME_CONFIGS[key2]

    print(f"[WARN] Game '{game_name}' not in configs, using generic.")
    return GameConfig(
        name=game_name.title(),
        goal=(
            "Reach the game’s winning ending by progressing the main story/puzzle chain and maximizing score. "
            "Explore, gather key items, solve gates, and avoid irreversible failure states."
        ),
        max_score=100,
        hints=[
            "Explore systematically",
            "Examine everything",
            "Try alternative verbs",
            "Take notes on locks/codes",
        ],
    )


async def play(steps):
    from fastmcp import Client
    from mcp_server import mcp

    async with Client(mcp) as client:
        return await Agent("zork1").run(client, game="zork1", max_steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("story", type=Path, help="Local story file for Jericho")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--model", help="Enable Hugging Face inference with the specified model ID")
    args = parser.parse_args()
    if not args.story.is_file():
        parser.error("Choose an existing story file")
    os.environ["JERICHO_STORY"] = str(args.story.resolve())
    if args.model:
        if not os.getenv("HF_TOKEN"):
            parser.error("Set HF_TOKEN for hosted inference")
        LLM_MODEL = args.model
        LLM_CLIENT = InferenceClient(token=os.environ["HF_TOKEN"], timeout=TIMEOUT)
    print(asyncio.run(play(args.steps)))
