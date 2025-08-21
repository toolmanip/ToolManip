import json
import sys, pathlib
import utils
from utils import run_vlm_dialog

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  
with open("VLM/Original_Img_URL.json", "r") as f:
    dataURL = json.load(f)

OriSceneImg = dataURL["Original Scene Img URL"]
OriToolImg = dataURL["Original Tool Img URL"]

task = utils.task


steps = [
    {
        "name": "task_understanding",
        "prompt_key": "step1_task_understanding",
        "vars": {"task": task},
        "images": [OriSceneImg],
    },
    {
        "name": "tool_identification",
        "prompt_key": "step2_tool_identification",
        "vars": {},
        "images": [OriToolImg],
    },
    {
        "name": "tool_selection",
        "prompt_key": "step3_tool_selection",
        "vars": {"task": task, "tool_list": "{prev_output}"},
        "images": None,
    },
    {
        "name": "task_planning",
        "prompt_key": "step4_task_planning",
        "vars": {"task": task, "tool": "{prev_output}"},
        "images": None,
    },
]

result = run_vlm_dialog(
    agent_idx=1,
    steps=steps,
    history_k=1,
    prompt_bundle_name="1",  
)

print(json.dumps(result, ensure_ascii=False, indent=2))