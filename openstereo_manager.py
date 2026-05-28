"""OpenStereo 训练任务管理器"""
import asyncio
import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import subprocess as _subprocess

from config import OPENSTEREO_ROOT, OPENSTEREO_ENV


class StereoTask:
    def __init__(self, task_id: str, config: dict):
        self.id = task_id
        self.config = config
        self.status = "pending"
        self.process: Optional[asyncio.subprocess.Process] = None
        self.log_lines: list[str] = []
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.created_at = datetime.now()

    def to_dict(self):
        return {
            "id": self.id,
            "config": self.config,
            "status": self.status,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "created_at": self.created_at.isoformat(),
            "log_count": len(self.log_lines),
        }


def _subprocess_check_output(args: list[str]) -> str:
    return _subprocess.check_output(args, text=True)


class OpenStereoManager:
    def __init__(self):
        self.tasks: dict[str, StereoTask] = {}
        self._log_callbacks: dict[str, list] = {}

    def get_environments(self) -> dict:
        environments = {
            "webui": {"label": "WebUI 当前环境", "command": "python"},
        }
        conda = shutil.which("conda")
        if not conda:
            return environments
        try:
            output = _subprocess_check_output([conda, "env", "list", "--json"])
            data = json.loads(output)
        except Exception:
            return environments
        for env_path in data.get("envs", []):
            path = Path(env_path)
            name = path.name
            python = path / "bin" / "python"
            if python.exists():
                environments[f"conda:{name}"] = {
                    "label": f"Conda: {name}",
                    "command": str(python),
                }
        return environments

    def get_environment_command(self, key: str) -> str:
        envs = self.get_environments()
        return envs.get(key, envs["openstereo"] if "openstereo" in envs else envs["webui"])["command"]

    def get_configs(self) -> dict[str, list[str]]:
        """获取按模型分组的 yaml 配置文件"""
        configs: dict[str, list[str]] = {}
        cfgs_dir = OPENSTEREO_ROOT / "cfgs"
        for model_dir in sorted(cfgs_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            yamls = sorted(f.name for f in model_dir.glob("*.yaml"))
            if yamls:
                configs[model_dir.name] = yamls
        return configs

    def get_datasets(self) -> list[str]:
        """获取可用数据集目录"""
        dataset_root = OPENSTEREO_ROOT.parent / "dataset"
        if not dataset_root.is_dir():
            return []
        return sorted([d.name for d in dataset_root.iterdir() if d.is_dir()])

    async def start_training(self, config: dict) -> str:
        task_id = str(uuid.uuid4())[:8]
        task = StereoTask(task_id, config)
        self.tasks[task_id] = task
        asyncio.create_task(self._run_training(task))
        return task_id

    async def _run_training(self, task: StereoTask):
        task.status = "running"
        task.start_time = datetime.now()

        cfg_file = task.config["cfg_file"]
        extra_tag = task.config.get("extra_tag", "default")
        workers = task.config.get("workers", 8)
        device = task.config.get("device", "0")
        dist_mode = task.config.get("dist_mode", False)
        train_env = task.config.get("train_env", OPENSTEREO_ENV)
        python_cmd = self.get_environment_command(train_env)

        cmd_parts = [f"CUDA_VISIBLE_DEVICES={device}"]
        if dist_mode:
            nproc = len(device.split(","))
            cmd_parts.append(
                f"torchrun --nproc_per_node={nproc} --rdzv_backend=c10d --rdzv_endpoint=localhost:29500"
            )
        cmd_parts.append(python_cmd if not dist_mode else "")
        cmd_parts.append("tools/train.py")
        cmd_parts.append(f"--cfg_file {cfg_file}")
        cmd_parts.append(f"--save_root_dir ./output")
        cmd_parts.append(f"--extra_tag {extra_tag}")
        cmd_parts.append(f"--workers {workers}")
        if dist_mode:
            cmd_parts.append("--dist_mode")

        cmd = " ".join(p for p in cmd_parts if p)

        task.log_lines.append(f"Working dir: {OPENSTEREO_ROOT}")
        task.log_lines.append(f"Using train env: {train_env}")
        task.log_lines.append(f"Command: {cmd}")

        try:
            task.process = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(OPENSTEREO_ROOT),
            )

            async for line in task.process.stdout:
                decoded = line.decode("utf-8", errors="replace").rstrip()
                task.log_lines.append(decoded)
                for cb in self._log_callbacks.get(task.id, []):
                    try:
                        await cb(task.id, decoded)
                    except Exception:
                        pass

            await task.process.wait()
            if task.status == "running":
                task.status = "completed" if task.process.returncode == 0 else "failed"

        except Exception as e:
            task.status = "failed"
            task.log_lines.append(f"ERROR: {str(e)}")
        finally:
            task.end_time = datetime.now()

    async def stop_training(self, task_id: str):
        task = self.tasks.get(task_id)
        if not task or not task.process:
            return False
        task.status = "stopped"
        task.process.terminate()
        try:
            await asyncio.wait_for(task.process.wait(), timeout=10)
        except asyncio.TimeoutError:
            task.process.kill()
        return True

    def get_task(self, task_id: str) -> Optional[StereoTask]:
        return self.tasks.get(task_id)

    def get_all_tasks(self) -> list[dict]:
        return [t.to_dict() for t in self.tasks.values()]

    def get_logs(self, task_id: str, offset: int = 0) -> list[str]:
        task = self.tasks.get(task_id)
        if not task:
            return []
        return task.log_lines[offset:]

    def get_log_count(self, task_id: str) -> int:
        task = self.tasks.get(task_id)
        return len(task.log_lines) if task else 0

    def add_log_callback(self, task_id: str, callback):
        if task_id not in self._log_callbacks:
            self._log_callbacks[task_id] = []
        self._log_callbacks[task_id].append(callback)

    def remove_log_callback(self, task_id: str, callback):
        if task_id in self._log_callbacks:
            self._log_callbacks[task_id] = [
                cb for cb in self._log_callbacks[task_id] if cb != callback
            ]
