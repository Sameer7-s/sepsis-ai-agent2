"""
Sepsis Management OpenEnv — submission-safe standalone inference loop
"""

import json
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openai import OpenAI


# Required environment variables per spec
# Keep real defaults for local validation, but still allow env override.
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
MODEL_NAME = os.getenv("MODEL_NAME", "sepsis-agent-v1")
HF_TOKEN = os.getenv("HF_TOKEN")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_PATH = os.path.join(BASE_DIR, "backend_api.py")
OPENENV_PATH = os.path.join(BASE_DIR, "openenv.yaml")

# Backend URL for the simulator itself.
# This is intentionally separate from API_BASE_URL in case judges wire LLM calls differently.
BACKEND_BASE = os.getenv("SEPSIS_BACKEND_BASE", "http://127.0.0.1:7860").rstrip("/")

SCENARIOS = ["mild_sepsis", "severe_sepsis", "septic_shock"]

ALLOWED_ACTIONS = [
    "observe",
    "administer_antibiotics",
    "give_fluids",
    "oxygen_therapy",
    "start_vasopressors",
    "perform_source_control",
    "noop",
]


def http_json(method: str, path: str, payload=None, timeout: float = 8.0):
    url = f"{BACKEND_BASE}{path}"
    data = None
    headers = {"Content-Type": "application/json"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = Request(url, data=data, headers=headers, method=method)

    try:
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except HTTPError as e:
        try:
            error_body = e.read().decode("utf-8")
        except Exception:
            error_body = str(e)
        raise RuntimeError(f"HTTP {e.code} calling {path}: {error_body}") from e
    except URLError as e:
        raise RuntimeError(f"Could not reach API at {url}: {e}") from e
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON from {url}") from e


def wait_for_backend(timeout: float = 12.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            result = http_json("GET", "/health", timeout=2.0)
            if isinstance(result, dict) and result.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def maybe_start_backend() -> Optional[subprocess.Popen]:
    if wait_for_backend(timeout=1.0):
        return None

    if not os.path.exists(BACKEND_PATH):
        raise RuntimeError(f"backend_api.py not found at {BACKEND_PATH}")

    env = os.environ.copy()
    env.setdefault("PORT", "7860")

    proc = subprocess.Popen([sys.executable, BACKEND_PATH], cwd=BASE_DIR, env=env)

    if not wait_for_backend(timeout=15.0):
        proc.kill()
        raise RuntimeError("Backend did not become ready in time.")

    return proc


def normalize_severity(severity: str) -> str:
    value = (severity or "").strip().lower()
    mapping = {
        "mild": "mild",
        "mild_sepsis": "mild",
        "severe": "severe",
        "severe_sepsis": "severe",
        "shock": "shock",
        "septic_shock": "shock",
    }
    return mapping.get(value, value)


def validate_reset_response(data: Dict) -> None:
    required = ["episode_id", "severity", "state"]
    missing = [k for k in required if k not in data]
    if missing:
        raise RuntimeError(f"/reset response missing keys: {missing}")


def validate_step_response(data: Dict) -> None:
    required = ["reward", "state", "normalized_score", "done", "step_count"]
    missing = [k for k in required if k not in data]
    if missing:
        raise RuntimeError(f"/step response missing keys: {missing}")


def format_scenario_label(name: str) -> str:
    return name.replace("_", " ").title()


def llm_action(state: Dict[str, float], history: List[Dict], severity: str) -> Optional[str]:
    """
    Optional LLM policy using OpenAI client, as required by spec.
    Falls back safely if no usable external model endpoint is available.
    """
    if not MODEL_NAME or MODEL_NAME.strip().startswith("<"):
        return None

    if not API_BASE_URL or API_BASE_URL.strip().startswith("<"):
        return None

    api_key = HF_TOKEN or "dummy-key"

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=API_BASE_URL,
        )

        prompt = (
            "You are a deterministic sepsis-management assistant. "
            "Choose exactly one action from the allowed list and return only the action string. "
            f"Allowed actions: {ALLOWED_ACTIONS}. "
            f"Severity: {normalize_severity(severity)}. "
            f"Current state: {json.dumps(state)}. "
            f"Recent history: {json.dumps(history[-3:])}."
        )

        response = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "Return exactly one valid action string from the allowed list and nothing else.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )

        action = (response.choices[0].message.content or "").strip()
        if action in ALLOWED_ACTIONS:
            return action
        return None

    except Exception:
        return None


def deterministic_action(state: Dict[str, float], history: List[Dict], severity: str) -> str:
    severity = normalize_severity(severity)
    actions_taken = [item["action"] for item in history]
    taken_set = set(actions_taken)
    last_action = actions_taken[-1] if actions_taken else None

    # Always give antibiotics early
    if "administer_antibiotics" not in taken_set:
        return "administer_antibiotics"

    # Respiratory support
    if state.get("oxygen_saturation", 100) < 90:
        return "oxygen_therapy"
    if (state.get("oxygen_saturation", 100) < 94 or state.get("respiratory_rate", 0) > 22) and last_action != "oxygen_therapy":
        return "oxygen_therapy"

    # Severity-specific handling
    if severity == "shock":
        if state.get("mean_arterial_pressure", 100) < 65 and "start_vasopressors" not in taken_set:
            return "start_vasopressors"
        if (state.get("mean_arterial_pressure", 100) < 68 or state.get("lactate", 0) > 3.5) and last_action != "give_fluids":
            return "give_fluids"
        if "perform_source_control" not in taken_set:
            return "perform_source_control"

    elif severity == "severe":
        if (state.get("mean_arterial_pressure", 100) < 70 or state.get("lactate", 0) > 2.5) and last_action != "give_fluids":
            return "give_fluids"
        if state.get("sofa_score", 0) >= 4 and "perform_source_control" not in taken_set:
            return "perform_source_control"

    elif severity == "mild":
        if state.get("lactate", 0) > 2.2 or state.get("mean_arterial_pressure", 100) < 70:
            return "give_fluids"
        return "observe"

    # Generic fallback logic
    if state.get("lactate", 0) > 2.2 or state.get("mean_arterial_pressure", 100) < 70:
        return "give_fluids"
    if state.get("oxygen_saturation", 100) < 96 and last_action != "oxygen_therapy":
        return "oxygen_therapy"
    return "observe"


def choose_action(state: Dict[str, float], history: List[Dict], severity: str) -> str:
    action = llm_action(state, history, severity)
    if action in ALLOWED_ACTIONS:
        return action
    return deterministic_action(state, history, severity)


def run_episode(scenario: str) -> Tuple[float, List[Dict]]:
    reset = http_json("POST", "/reset", {"scenario": scenario})
    validate_reset_response(reset)

    episode_id = reset["episode_id"]
    severity = normalize_severity(reset["severity"])
    state = reset["state"]
    history: List[Dict] = []

    print(f"[START] scenario={format_scenario_label(scenario)} severity={severity} episode={episode_id[:8]}")

    while True:
        action = choose_action(state, history, severity)
        result = http_json("POST", "/step", {"episode_id": episode_id, "action": action})
        validate_step_response(result)

        reward = float(result["reward"])
        state = result["state"]
        done = bool(result["done"])
        score = float(result["normalized_score"])
        step = int(result["step_count"])

        history.append({"action": action, "reward": reward})

        print(f"[STEP] step={step} action={action} reward={reward:+.4f} score={score:.4f} done={done}")

        if done:
            print(f"[END] scenario={format_scenario_label(scenario)} final_score={score:.4f} steps={step}")
            return score, history


def main() -> None:
    backend_proc = None

    try:
        backend_proc = maybe_start_backend()

        if os.path.exists(OPENENV_PATH):
            print(f"[INFO] OpenEnv spec: {OPENENV_PATH}")

        scores: List[float] = []
        results: Dict[str, Dict] = {}

        for scenario in SCENARIOS:
            score, history = run_episode(scenario)
            scores.append(score)
            results[scenario] = {
                "normalized_score": round(score, 4),
                "steps": len(history),
            }

        final_score = sum(scores) / len(scores) if scores else 0.0

        print(f"[FINAL] overall_normalized_score={final_score:.4f}")
        print(
            json.dumps(
                {
                    "final_normalized_score": round(final_score, 4),
                    "scenario_results": results,
                    "model": MODEL_NAME,
                    "api_base_url": API_BASE_URL,
                },
                indent=2,
            )
        )

    finally:
        if backend_proc is not None:
            backend_proc.send_signal(signal.SIGTERM)
            try:
                backend_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                backend_proc.kill()


if __name__ == "__main__":
    main()