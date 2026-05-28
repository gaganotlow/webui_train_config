"""训练任务管理器"""
import ast
import asyncio
import json
import shlex
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

from config import DEFAULT_TRAIN_ENV, DEFAULT_PROJECT, PROJECTS


def subprocess_check_output(args: list[str]) -> str:
    import subprocess

    return subprocess.check_output(args, text=True)


class TrainTask:
    def __init__(self, task_id: str, config: dict):
        self.id = task_id
        self.config = config
        self.status = "pending"  # pending, running, completed, failed, stopped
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


class TrainManager:
    def __init__(self):
        self.tasks: dict[str, TrainTask] = {}
        self._log_callbacks: dict[str, list] = {}
        self.project_root_override: Optional[Path] = None

    @property
    def project_root(self) -> Path:
        if self.project_root_override:
            return self.project_root_override
        return PROJECTS[DEFAULT_PROJECT]

    @property
    def models_dir(self) -> Path:
        return self.project_root / "ultralytics" / "cfg" / "models"

    @property
    def datasets_dir(self) -> Path:
        return self.project_root / "ultralytics" / "cfg" / "datasets"

    def get_environments(self) -> dict:
        environments = {
            "webui": {
                "label": "WebUI 当前环境",
                "command": sys.executable,
            }
        }
        conda = shutil.which("conda")
        if not conda:
            return environments

        try:
            output = subprocess_check_output([conda, "env", "list", "--json"])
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

    def get_model_configs(self) -> dict:
        configs = {}
        if not self.models_dir.exists():
            return configs
        for version_dir in sorted(self.models_dir.iterdir()):
            if not version_dir.is_dir():
                continue
            version_name = version_dir.name.upper()
            tasks = {}
            for yaml_file in sorted(version_dir.rglob("*.yaml")):
                name = yaml_file.name
                task = "det"
                for t in ("seg", "cls", "pose", "obb"):
                    if t in name:
                        task = t
                        break
                tasks.setdefault(task, []).append(name)
            if tasks:
                configs[version_name] = tasks
        return configs

    def get_pretrained_weights(self) -> dict:
        weights = {}
        for pt in sorted(self.project_root.glob("*.pt")):
            weights[pt.name] = str(pt)
        return weights

    def get_train_scripts(self) -> list[dict]:
        scripts = []
        for path in sorted(self.project_root.glob("train*.py")):
            parsed = self.parse_train_script(path.name)
            scripts.append({
                "name": path.name,
                "path": str(path),
                "config": parsed,
            })
        return scripts

    def parse_train_script(self, script_name: str) -> dict:
        path = self.project_root / script_name
        if not path.exists() or path.parent != self.project_root:
            raise FileNotFoundError(f"Training script {script_name} not found")

        tree = ast.parse(path.read_text())
        config = {"script_name": script_name}

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "YOLO" and node.args:
                config["model_yaml"] = ast.literal_eval(node.args[0])
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr == "load" and node.args:
                config["pretrained"] = ast.literal_eval(node.args[0])
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr == "train":
                for kw in node.keywords:
                    if kw.arg:
                        config[kw.arg] = ast.literal_eval(kw.value)

        if "data" in config:
            config["data_yaml"] = config.pop("data")
        return config

    def get_datasets(self) -> list[dict]:
        """获取可用的数据集配置"""
        datasets = []
        for f in self.datasets_dir.glob("*.yaml"):
            with open(f) as fh:
                data = yaml.safe_load(fh)
            datasets.append({
                "name": f.stem,
                "path": str(f),
                "nc": data.get("nc", 0),
                "names": data.get("names", []),
            })
        return datasets

    def get_dataset_content(self, name: str) -> dict:
        """读取数据集配置内容"""
        path = self.datasets_dir / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Dataset {name} not found")
        with open(path) as f:
            return yaml.safe_load(f)

    def save_dataset(self, name: str, content: dict) -> str:
        """保存数据集配置"""
        path = self.datasets_dir / f"{name}.yaml"
        dataset_content = {
            "path": content["path"],
            "train": content["train"],
            "val": content["val"],
            "nc": content["nc"],
            "names": content["names"],
        }
        with open(path, "w") as f:
            yaml.dump(dataset_content, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        return str(path)

    def generate_train_script(self, config: dict) -> str:
        """生成训练脚本"""
        model_yaml = config.get("model_yaml", "yolo11-seg.yaml")
        pretrained = config.get("pretrained", "")
        data_yaml = config.get("data_yaml", "data_ns.yaml")

        # 训练参数
        params = {
            "data": data_yaml,
            "imgsz": config.get("imgsz", 640),
            "epochs": config.get("epochs", 100),
            "batch": config.get("batch", 16),
            "workers": config.get("workers", 8),
            "device": config.get("device", "0"),
            "project": config.get("project", "runs/train"),
            "name": config.get("name", "exp"),
        }

        # 可选参数
        optional_params = [
            "optimizer", "lr0", "lrf", "momentum", "weight_decay",
            "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
            "box", "cls", "dfl", "patience", "save_period",
            "cache", "amp", "deterministic", "cos_lr", "close_mosaic",
            "dropout", "seed", "val", "rect", "single_cls",
        ]
        for p in optional_params:
            if p in config and config[p] is not None:
                params[p] = config[p]

        # 构建脚本
        load_line = ""
        if pretrained:
            load_line = f'.load("{pretrained}")'

        params_str = ",\n            ".join(f'{k}={repr(v)}' for k, v in params.items())

        script = f'''from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("{model_yaml}"){load_line}

    model.train(
            {params_str},
    )
'''
        return script

    def _get_script_path(self, task_id: str, config: dict) -> Path:
        output_name = config.get("output_script_name", "").strip()
        if not output_name:
            return self.project_root / f"_webui_train_{task_id}.py"
        if not output_name.endswith(".py"):
            output_name = f"{output_name}.py"
        path = self.project_root / output_name
        if path.parent != self.project_root:
            raise ValueError("Script name must be a file name under project root")
        return path

    async def start_training(self, config: dict) -> str:
        """启动训练任务"""
        task_id = str(uuid.uuid4())[:8]
        task = TrainTask(task_id, config)

        script_content = self.generate_train_script(config)
        script_path = self._get_script_path(task_id, config)
        script_path.write_text(script_content)

        task.config["script_path"] = str(script_path)
        task.config["script_content"] = script_content
        self.tasks[task_id] = task

        asyncio.create_task(self._run_training(task))

        return task_id

    def get_environment_command(self, key: str) -> str:
        environments = self.get_environments()
        return environments.get(key, environments[DEFAULT_TRAIN_ENV])["command"]

    async def _run_training(self, task: TrainTask):
        """执行训练进程"""
        task.status = "running"
        task.start_time = datetime.now()

        script_path = task.config["script_path"]

        try:
            train_env = task.config.get("train_env", DEFAULT_TRAIN_ENV)
            command = self.get_environment_command(train_env)
            args = shlex.split(command) + [script_path]
            task.log_lines.append(f"Using train env: {train_env}")
            task.log_lines.append(f"Command: {' '.join(args)}")
            task.process = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(self.project_root),
            )

            async for line in task.process.stdout:
                decoded = line.decode("utf-8", errors="replace").rstrip()
                task.log_lines.append(decoded)

                # 通知回调
                for cb in self._log_callbacks.get(task.id, []):
                    try:
                        await cb(task.id, decoded)
                    except Exception:
                        pass

            await task.process.wait()

            if task.status == "running":  # 没有被手动停止
                task.status = "completed" if task.process.returncode == 0 else "failed"

        except Exception as e:
            task.status = "failed"
            task.log_lines.append(f"ERROR: {str(e)}")

        finally:
            task.end_time = datetime.now()
            if not task.config.get("keep_script"):
                Path(script_path).unlink(missing_ok=True)

    async def stop_training(self, task_id: str):
        """停止训练任务"""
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

    def get_task(self, task_id: str) -> Optional[TrainTask]:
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
