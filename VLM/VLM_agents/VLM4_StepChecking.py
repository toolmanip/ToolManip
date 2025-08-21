import json
import sys, pathlib
import utils
from utils import run_vlm

sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))  
with open("VLM/operating_URL.json", "r") as f:
    dataURL = json.load(f)
operatingImg = dataURL["OperatingImgURL"]

task = utils.task

with open("VLM/VLM1_Output.json", "r") as f:
    data = json.load(f)

stepList = [data["task_steps"][f"step{i}"] for i in range(1, 5)]
success_criteriaList = [data["success_criteria"][f"c{i}"] for i in range(1, 5)]


with open("VLM/multimodal_Data.json", "r") as f:
    multimodal_Data = json.load(f)
Err_Pos = multimodal_Data["Positional Error"]
Err_Force = multimodal_Data["Force Error"]
Err_Torque = multimodal_Data["Torque Error"]

taskStep=4

result = run_vlm(
    agent_idx=4,
    prompt_vars={"task": task,
                 "step":stepList[taskStep-1],
                 "success_criteria":success_criteriaList[taskStep-1],
                 "Pos_Error":Err_Pos,
                 "Force_Error":Err_Force,
                 "Torque_Error":Err_Torque
                 },
    image_urls=[operatingImg],
    history_k=1  
)

print(json.dumps(result, ensure_ascii=False, indent=2))