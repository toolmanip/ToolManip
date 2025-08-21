import json, time, pathlib, uuid
from typing import List, Dict, Any, Optional
from openai import OpenAI


BASE_DIR   = pathlib.Path(__file__).resolve().parent
PROMPT_DIR = BASE_DIR / "prompts"
MEM_DIR    = BASE_DIR / "memory"
PROMPT_DIR.mkdir(parents=True, exist_ok=True)
MEM_DIR.mkdir(parents=True, exist_ok=True)

## Choose VLM model ##
# ======== GPT-4o ========
BASE_URL = 'Your URL'
API_KEY  = 'Your API Key'
MODEL    = "gpt-4o"

# # ======== GPT 5 ========
# BASE_URL = "Your URL"
# API_KEY  = 'Your API Key'
# MODEL    = "gpt-5-chat"


# # ======== Qwen2.5-VL 32B ========
# BASE_URL = "Your URL"
# API_KEY  = 'Your API Key'
# MODEL    = "qwen/qwen2.5-vl-32b-instruct"


# ======== Gemma-3 27B ========
# BASE_URL = "Your URL"
# API_KEY  = 'Your API Key'
# MODEL    = "google/gemma-3-27b-it"


task = "Putty removal"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())

def _ensure(path: pathlib.Path):
    path.parent.mkdir(parents=True, exist_ok=True)

def load_json(path: pathlib.Path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return default

def save_json(path: pathlib.Path, obj: Any):
    _ensure(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_memory(idx: int) -> List[Dict[str, Any]]:
    return load_json(MEM_DIR / f"memory_{idx}.json", default=[])

def save_memory(idx: int, records: List[Dict[str, Any]]):
    save_json(MEM_DIR / f"memory_{idx}.json", records)

def append_memory(idx: int, record: Dict[str, Any]):
    recs = load_memory(idx)
    recs.append(record)
    save_memory(idx, recs)

def load_prompt(idx: int) -> Dict[str, Any]:
    """
    Prompt{idx}.json structure
    {
      "role": "",
      "instruction": "",
      "output_format": ""
    }
    """
    return load_json(PROMPT_DIR / f"Prompt{idx}.json",
                     default={"role":"", "instruction":"", "output_format":""})

def new_task_id() -> str:
    return uuid.uuid4().hex[:8]

# ======== VLM inference Function (Calling historical experience + inference + saving to memory) ========
def run_vlm(
    agent_idx: int,
    prompt_vars: Dict[str, Any],
    image_urls: Optional[List[str]] = None,
    history_k: int = 0,
    model: str = MODEL
) -> Dict[str, Any]:

    # 1) Load prompt template
    cfg = load_prompt(agent_idx)
    role = cfg.get("role", "")
    inst = cfg.get("instruction", "").format(**prompt_vars)
    fmt  = cfg.get("output_format", "")
    core_prompt = f"{role}\n{inst}\nOutput format: {fmt}".strip()

    # 2) Construct prompts（include historical data）
    messages: List[Dict[str, Any]] = []
    if history_k > 0:
        hist = load_memory(agent_idx)[-history_k:]
        for h in hist:           
            out_snip = (h.get("output") or "")[:800].replace("\n", " ")
            messages.append({"role": "system",
                             "content": f"[memory] task={h.get('task_id')} output={out_snip}"})

    messages.append({"role": "user", "content": core_prompt})
    if image_urls:
        for url in image_urls:
            messages.append({
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url}}]
            })

    # 3) Call the API for inference and output
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    resp = client.chat.completions.create(model=model, messages=messages, max_tokens=800)
    output = _extract_output(resp)

    # 4) Save memory
    tid = new_task_id()
    record = {
        "agent_idx": agent_idx,
        "task_id": tid,
        "prompt": core_prompt,
        "prompt_vars": prompt_vars,
        "output": output
    }
   
    print("[MEM_DIR]", MEM_DIR.resolve())

    append_memory(agent_idx, record)
    print("[MEM_FILE]", (MEM_DIR / f"memory_{agent_idx}.json").resolve())
    return {"task_id": tid, "prompt": core_prompt, "output": output}

# ======== CoT VLM Inference (Only for VLM 1)========
def _format_prompt_from_idx(prompt_idx: int, prompt_vars: Dict[str, Any]) -> str:
    cfg = load_prompt(prompt_idx)
    role = cfg.get("role", "")
    inst = cfg.get("instruction", "").format(**prompt_vars)
    fmt  = cfg.get("output_format", "")
    return f"{role}\n{inst}\nOutput format: {fmt}".strip()

def _llm_call(messages: List[Dict[str, Any]], model: str = MODEL) -> str:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    resp = client.chat.completions.create(model=model, messages=messages, max_tokens=800)
    return resp.choices[0].message.content.strip()

def run_vlm_dialog(
    agent_idx: int,
    steps: List[Dict[str, Any]],
    history_k: int = 0,
    model: str = MODEL,
    prompt_bundle_name: str = "1",
) -> Dict[str, Any]:
    bundle = load_prompt_bundle(prompt_bundle_name)
    messages: List[Dict[str, Any]] = []
    if history_k > 0:
        hist = load_memory(agent_idx)[-history_k:]
        for h in hist:
            out_snip = (h.get("output") or "")[:200].replace("\n", " ")
            messages.append({
                "role": "system",
                "content": f"[memory] task={h.get('task_id')} output={out_snip}"
            })

    tid = new_task_id()
    results = {"task_id": tid, "steps": []}
    prev_output = None

    for i, step in enumerate(steps, start=1):
        prompt_key = step["prompt_key"]               
        name = step.get("name", f"step_{i}")
        images = step.get("images")
        vars_in = dict(step.get("vars") or {})

        if prev_output is not None and "prev_output" not in vars_in:
            vars_in["prev_output"] = prev_output

        # generate prompt of current step 
        core_prompt = format_prompt_from_bundle(bundle, prompt_key, vars_in)

        messages.append({"role": "user", "content": core_prompt})
        if images:
            for url in images:
                messages.append({
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": url}}]
                })

        # Call VLM
        output = _llm_call(messages, model=model)

        messages.append({"role": "assistant", "content": output})

        # Save memory
        record = {
            "agent_idx": agent_idx,
            "task_id": tid,
            "step": i,
            "step_name": name,
            "prompt_key": prompt_key,
            "prompt": core_prompt,
            "prompt_vars": vars_in,
            "output": output,
        }
        append_memory(agent_idx, record)

        results["steps"].append({
            "name": name,
            "prompt_key": prompt_key,
            "prompt": core_prompt,
            "images": images or [],
            "output": output,
        })

        # Next step
        prev_output = output

    return results


def load_prompt_bundle(name: str) -> Dict[str, Any]:
    # Load Prompts
    path = PROMPT_DIR / f"P{name}.json"
    return load_json(path, default={"steps": {}})

def format_prompt_from_bundle(bundle: Dict[str, Any], prompt_key: str, vars_dict: Dict[str, Any]) -> str:
    node = (bundle.get("steps") or {}).get(prompt_key, {})
    role = node.get("role", "")
    inst = (node.get("instruction", "")).format(**vars_dict)
    fmt  = node.get("output_format", "")
    return f"{role}\n{inst}\nOutput format: {fmt}".strip()

def _extract_output(resp) -> str:
    if hasattr(resp, "choices"):
        return resp.choices[0].message.content.strip()

    if hasattr(resp, "model_dump"):
        data = resp.model_dump()
        if isinstance(data, dict) and "choices" in data:
            return (data["choices"][0]["message"]["content"] or "").strip()

    if isinstance(resp, dict):
        if "choices" in resp:
            return (resp["choices"][0]["message"]["content"] or "").strip()
        if "content" in resp and isinstance(resp["content"], str):
            return resp["content"].strip()
        if "text" in resp and isinstance(resp["text"], str):
            return resp["text"].strip()

    if isinstance(resp, (bytes, bytearray)):
        s = resp.decode("utf-8", errors="ignore").strip()
        try:
            data = json.loads(s)
            if "choices" in data:
                return (data["choices"][0]["message"]["content"] or "").strip()
            return s
        except Exception:
            return s

    if isinstance(resp, str):
        s = resp.strip()
        if not s:
            raise ValueError("Empty string response from API gateway.")
        try:
            data = json.loads(s)
            if "choices" in data:
                return (data["choices"][0]["message"]["content"] or "").strip()
            return s
        except Exception:
            return s

    raise TypeError(f"Unexpected response type: {type(resp)}")