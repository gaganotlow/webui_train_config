"""FastAPI 后端服务"""
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import DEFAULT_TRAIN_ENV, OPENSTEREO_ENV, WEBUI_HOST, WEBUI_PORT
from train_manager import TrainManager
from openstereo_manager import OpenStereoManager

app = FastAPI(title="训练管理中心")
manager = TrainManager()
stereo_manager = OpenStereoManager()


# ============ 数据模型 ============

class TrainConfig(BaseModel):
    train_env: str = DEFAULT_TRAIN_ENV
    output_script_name: str = ""
    keep_script: bool = False
    model_yaml: str = "yolo11-seg.yaml"
    pretrained: str = ""
    data_yaml: str = "data_ns.yaml"
    imgsz: int = 640
    epochs: int = 100
    batch: int = 16
    workers: int = 8
    device: str = "0"
    project: str = "runs/train"
    name: str = "exp"
    # 可选训练参数
    optimizer: Optional[str] = None
    lr0: Optional[float] = None
    lrf: Optional[float] = None
    momentum: Optional[float] = None
    weight_decay: Optional[float] = None
    save_period: Optional[int] = None
    cache: Optional[bool] = None
    amp: Optional[bool] = None
    deterministic: Optional[bool] = None
    cos_lr: Optional[bool] = None
    close_mosaic: Optional[int] = None
    dropout: Optional[float] = None
    box: Optional[float] = None
    cls: Optional[float] = None
    dfl: Optional[float] = None
    seed: Optional[int] = None
    val: Optional[bool] = None
    rect: Optional[bool] = None
    single_cls: Optional[bool] = None


class DatasetConfig(BaseModel):
    name: str
    path: str
    train: list[str]
    val: list[str]
    nc: int
    names: list[str]


# ============ API 路由 ============

@app.get("/")
async def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/projects")
async def get_projects():
    """获取当前项目路径"""
    return {"current_path": str(manager.project_root)}


@app.post("/api/projects")
async def set_project(body: dict):
    """设置项目路径"""
    path = body.get("path", "").strip()
    if not path:
        return {"error": "路径不能为空"}
    p = Path(path)
    if not p.is_dir():
        return {"error": f"路径不存在: {path}"}
    manager.project_root_override = p
    return {"status": "ok", "current_path": str(p)}


@app.get("/api/environments")
async def get_environments():
    """获取训练环境列表"""
    return {
        "default": DEFAULT_TRAIN_ENV,
        "environments": manager.get_environments(),
    }


@app.get("/api/models")
async def get_models():
    """获取可用模型配置"""
    return {
        "configs": manager.get_model_configs(),
        "pretrained": manager.get_pretrained_weights(),
    }


@app.get("/api/train/scripts")
async def get_train_scripts():
    """获取已有训练脚本"""
    return {"scripts": manager.get_train_scripts()}


@app.get("/api/train/scripts/{script_name}")
async def get_train_script(script_name: str):
    """解析训练脚本默认参数"""
    try:
        return manager.parse_train_script(script_name)
    except FileNotFoundError:
        return {"error": f"Training script {script_name} not found"}


@app.get("/api/datasets")
async def get_datasets():
    """获取数据集列表"""
    return {"datasets": manager.get_datasets()}


@app.get("/api/datasets/{name}")
async def get_dataset(name: str):
    """获取数据集详情"""
    try:
        return manager.get_dataset_content(name)
    except FileNotFoundError:
        return {"error": f"Dataset {name} not found"}


@app.put("/api/datasets/{name}")
async def update_dataset(name: str, config: DatasetConfig):
    """更新数据集配置"""
    path = manager.save_dataset(name, config.model_dump())
    return {"status": "ok", "path": path}


@app.post("/api/train/start")
async def start_training(config: TrainConfig):
    """启动训练"""
    task_id = await manager.start_training(config.model_dump())
    return {"task_id": task_id, "status": "started"}


@app.post("/api/train/preview")
async def preview_training(config: TrainConfig):
    """预览生成的训练脚本"""
    return {"script": manager.generate_train_script(config.model_dump())}


@app.post("/api/train/{task_id}/stop")
async def stop_training(task_id: str):
    """停止训练"""
    result = await manager.stop_training(task_id)
    return {"status": "stopped" if result else "not_found"}


@app.get("/api/train/tasks")
async def get_tasks():
    """获取所有任务"""
    return {"tasks": manager.get_all_tasks()}


@app.get("/api/train/{task_id}")
async def get_task(task_id: str):
    """获取任务详情"""
    task = manager.get_task(task_id)
    if not task:
        return {"error": "Task not found"}
    return task.to_dict()


@app.get("/api/train/{task_id}/logs")
async def get_logs(task_id: str, offset: int = 0):
    """获取训练日志"""
    logs = manager.get_logs(task_id, offset)
    return {"logs": logs, "offset": offset, "total": manager.get_log_count(task_id)}


@app.get("/api/train/{task_id}/script")
async def get_script(task_id: str):
    """获取生成的训练脚本"""
    task = manager.get_task(task_id)
    if not task:
        return {"error": "Task not found"}
    return {"script": task.config.get("script_content", "")}


# ============ OpenStereo API ============

class StereoTrainConfig(BaseModel):
    train_env: str = OPENSTEREO_ENV
    cfg_file: str
    extra_tag: str = "default"
    workers: int = 8
    device: str = "0"
    dist_mode: bool = False


@app.get("/api/stereo/environments")
async def get_stereo_environments():
    return {"environments": stereo_manager.get_environments()}


@app.get("/api/stereo/configs")
async def get_stereo_configs():
    return {"configs": stereo_manager.get_configs()}


@app.get("/api/stereo/datasets")
async def get_stereo_datasets():
    return {"datasets": stereo_manager.get_datasets()}


@app.post("/api/stereo/train/start")
async def start_stereo_training(config: StereoTrainConfig):
    task_id = await stereo_manager.start_training(config.model_dump())
    return {"task_id": task_id, "status": "started"}


@app.post("/api/stereo/train/{task_id}/stop")
async def stop_stereo_training(task_id: str):
    result = await stereo_manager.stop_training(task_id)
    return {"status": "stopped" if result else "not_found"}


@app.get("/api/stereo/train/tasks")
async def get_stereo_tasks():
    return {"tasks": stereo_manager.get_all_tasks()}


@app.get("/api/stereo/train/{task_id}/logs")
async def get_stereo_logs(task_id: str, offset: int = 0):
    logs = stereo_manager.get_logs(task_id, offset)
    return {"logs": logs, "offset": offset, "total": stereo_manager.get_log_count(task_id)}


# ============ WebSocket 实时日志 ============

@app.websocket("/ws/logs/{task_id}")
async def websocket_logs(websocket: WebSocket, task_id: str):
    """WebSocket实时日志推送"""
    await websocket.accept()

    # 查找任务（YOLO 或 OpenStereo）
    task = manager.get_task(task_id)
    mgr = manager
    if not task:
        task = stereo_manager.get_task(task_id)
        mgr = stereo_manager
    if not task:
        await websocket.send_json({"error": "Task not found"})
        await websocket.close()
        return

    for line in task.log_lines:
        await websocket.send_json({"type": "log", "data": line})

    if task.status in ("completed", "failed", "stopped"):
        await websocket.send_json({"type": "status", "data": task.status})
        await websocket.close()
        return

    queue = asyncio.Queue()

    async def on_log(tid, line):
        if tid == task_id:
            await queue.put(line)

    mgr.add_log_callback(task_id, on_log)

    try:
        while True:
            try:
                line = await asyncio.wait_for(queue.get(), timeout=30)
                await websocket.send_json({"type": "log", "data": line})
            except asyncio.TimeoutError:
                await websocket.send_json({"type": "ping"})

            if task.status in ("completed", "failed", "stopped"):
                await websocket.send_json({"type": "status", "data": task.status})
                break

    except WebSocketDisconnect:
        pass
    finally:
        mgr.remove_log_callback(task_id, on_log)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=WEBUI_HOST, port=WEBUI_PORT)
