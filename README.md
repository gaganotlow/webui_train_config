# YOLO Training WebUI

一个用于远程启动 Ultralytics YOLO 训练、编辑数据集 yaml、实时查看训练日志的轻量 WebUI。

## 启动

```bash
cd /data2/shendu/code/train/webui_train
pip install -r requirements.txt
python app.py
```

浏览器打开：`http://服务器IP:8080`

## 功能

- 选择 YOLO11 / YOLO26 的检测、分割、分类、姿态、OBB 模型配置
- 选择预训练权重和数据集 yaml
- 配置常用训练参数：imgsz、epochs、batch、workers、device、project、name
- 配置部分高级参数：optimizer、lr0、lrf、momentum、weight_decay、loss 权重、AMP、cache、cos_lr 等
- 编辑 `ultralytics/cfg/datasets/*.yaml`
- 预览生成的训练脚本
- 启动训练并通过 WebSocket 实时查看日志
- 停止正在运行的训练任务

## 注意

训练脚本会在 `/data2/shendu/code/train/ultralytics-v26/ultralytics` 下临时生成 `_webui_train_<task_id>.py`，训练结束后自动删除。

当前任务记录保存在后端进程内存中，重启 WebUI 后任务列表会清空，但 Ultralytics 自己保存的训练结果目录不受影响。
