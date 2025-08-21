import json
import sys, pathlib
import utils
from utils import run_vlm



sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])) 
with open("VLM/Dotted_Object_URL.json", "r") as f:
    dataURL = json.load(f)
dottedImg_Tool = dataURL["Dotted Object Img URL"]

with open("VLM/Dotted_Tool_URL.json", "r") as f:
    dataURL = json.load(f)
dottedImg_Object = dataURL["Dotted Tool Img URL"]

with open("VLM/VLM1_Output.json", "r") as f:
    data = json.load(f)

tool = data["tool"]["name"]
object = data["object"]["name"]
task_step = data["task_steps"]

task = utils.task

result = run_vlm(
    agent_idx=2,
    prompt_vars={ "task": task,
                  "task_step":task_step,
                  "tool":tool,
                  "object":object
                  },
    image_urls=[dottedImg_Tool, dottedImg_Object],
   
    history_k=1
)

print(json.dumps(result, ensure_ascii=False, indent=2))


