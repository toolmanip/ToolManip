# -*- coding: utf-8 -*-
import json
import sys, pathlib
import utils
from utils import run_vlm

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  
with open("VLM/Final_Tool_URL.json", "r") as f:
    dataURL = json.load(f)
FinalImg_Tool = dataURL["Final Tool Img URL"]

with open("VLM/Final_Object_URL.json", "r") as f:
    dataURL = json.load(f)
FinalImg_Object = dataURL["Final Object Img URL"]

task = utils.task

with open("VLM/VLM1_Output.json", "r") as f:
    taskstep = json.load(f)
step1 = taskstep["task_steps"]["step1"]
step2 = taskstep["task_steps"]["step2"]
step3 = taskstep["task_steps"]["step3"]
step4 = taskstep["task_steps"]["step4"]

result = run_vlm(
    agent_idx=3,
    prompt_vars={"task": task,
                 "step1":step1,
                 "step2":step2,
                 "step3":step3,
                 "step4":step4,
                 },
    image_urls=[FinalImg_Tool, FinalImg_Object],
    history_k=1  
)

print(json.dumps(result, ensure_ascii=False, indent=2))