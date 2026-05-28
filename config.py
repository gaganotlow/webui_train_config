"""WebUI配置文件"""
from pathlib import Path

# 项目列表：可以配置多个 ultralytics 项目路径
PROJECTS = {
    "yolo26": Path("/data2/shendu/code/train/ultralytics-v26/ultralytics"),
}
DEFAULT_PROJECT = "yolo26"

# OpenStereo 配置
OPENSTEREO_ROOT = Path("/data2/shendu/code/ruoyu/openstereo_add_banet/OpenStereo")
OPENSTEREO_ENV = "openstereo"

# 训练环境配置
DEFAULT_TRAIN_ENV = "webui"

# WebUI 服务配置
WEBUI_HOST = "192.168.111.4"
WEBUI_PORT = 7860
