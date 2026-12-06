# 基于目标检测的手势操控 · Windows 单手鼠标

用普通摄像头和一只手操作 Windows 桌面：移动手掌控制指针，捏合选择和拖放文件，张掌双击，握拳打开右键菜单，竖起拇指滚动页面。MediaPipe 负责检测手掌和回归 21 个关键点，随仓库提供的四类模型识别手型，程序通过 Windows 原生鼠标事件执行操作。日常使用在 CPU 上运行，无需安装 CUDA 或重新训练。

## 快速开始

已验证环境为 Windows 11 x64 和 **64 位 CPython 3.14**。准备一台系统可识别的摄像头，在普通桌面会话中运行。如果使用 ZIP 下载，先解压，再在含 `requirements.txt` 的目录打开 PowerShell。

**1. 安装依赖并取得视觉模型。** 在同一 PowerShell 窗口执行：

```powershell
py -3.14 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --only-binary=:all: -r requirements.txt
& $py -m pip check
& $py -m tools.fetch_model
```

最后一条命令下载并校验官方视觉模型 `models/hand_landmarker.task`。手型分类器 `models/palm_gestures.npz` 已随仓库提供。首次安装和下载需要网络，之后可离线运行。

**2. 预览掌心定位。** 将一只手完整放进摄像头画面，移动手掌观察骨架和位置变化。这个模式只显示预览，20 秒后自动结束。

```powershell
& $py -m handmouse.realtime --pointer-only --palm-only --seconds 20
```

**3. 启动桌面控制。** 先让操作手自然放松，按 **F8** 启用，移到一个文件图标，轻捏拇指与食指再松开即可选中。再次按 **F8** 暂停；按 **Ctrl + Alt + F12** 急停并释放按键。

```powershell
& $py -m handmouse.realtime --live --palm-only
```

以后再打开 PowerShell 时，在仓库根目录重新执行 `$py = '.\.venv\Scripts\python.exe'` 和启动命令即可。

## 手势

| 操作 | 怎样做 | Windows 中的效果 |
| --- | --- | --- |
| 移动 | 平移手掌 | 移动指针；手指可以保持放松 |
| 单击、长按、拖放 | 拇食捏合时按下左键，松开时释放。拖动时保持捏合并平移手掌 | 选中文件、拖动窗口、跨窗拖放、划选文字 |
| 双击 | 从放松姿势转为完全张掌 | 触发一次双击；放松后可再次触发 |
| 右击 | 从放松姿势握拳 | 触发一次右键点按，保持握拳只触发一次 |
| 纵向滚动 | 竖起拇指，上下平移手掌 | 滚动当前文档或网页 |
| 扩展操作 | 空闲时按 Ctrl + Alt + F9 换层；拇食、拇中、拇无名指捏合分别对应中键、后退、前进 | 中键和侧键效果取决于应用；用相同快捷键切回普通层 |

## 摄像头与校准

- **摄像头没有画面**：在 Windows 设置中允许桌面应用使用摄像头，退出占用相机的程序。可在命令末尾加 `--camera 1` 切换设备，或用 `--camera-backend dshow`、`--camera-backend msmf` 切换采集方式。
- **有骨架，启用后指针仍不跟手**：先确认预览状态和 F8 启用状态。可加 `--hand Left` 或 `--hand Right` 选择模型输出的手别。下方校准可记录当前操作手和舒适活动范围。
- **指针难以覆盖屏幕**：重新校准。用 L/R 指定实际操作手，再用食指依次指向舒适区左上、右下和中心，每处停稳按空格。校准完成后回到掌心控制。多屏用户可在启动命令后加 `--primary-monitor` 仅映射主屏。

```powershell
$cal = 'runs/cal-' + (Get-Date -Format yyyyMMdd-HHmmss)
& $py -m handmouse.calibrate --camera 0 --out $cal
& $py -m handmouse.realtime --live --palm-only --calibration "$cal/calibration.json"
```

也可先用随附的公开图片检查推理安装。输出目录中的 `overlay.png` 应显示手部骨架。实时会话的诊断记录默认保存在本机 `runs/s5/`。

```powershell
& $py -m handmouse.preview --image assets/sample_hand.jpg --out ("runs/image-" + (Get-Date -Format yyyyMMdd-HHmmss))
```

## 模型与实验

手型网络将 21 个关键点的二维坐标归一化，输入 42→64→32→4 的分类器，输出其他、张掌、握拳或竖拇指。公开留出集有 508 只有效测试手，部署分类器的四类 macro-F1 为 0.9787。控制器结合置信度、手指几何和动作时序决定何时发出鼠标事件。要体验纯几何对照，可在实时启动命令后加 `--palm-geometry`。

- `handmouse/` 是感知、校准、手型识别和 Windows 输入实现。
- `tools/prepare_hagrid384.py`、`experiments/static.py` 和 `experiments/palm_pose.py` 分别用于公开数据准备、迁移训练对照及最终掌型分类器训练。运行鼠标只用发布的权重。
- 数据划分、网络图、训练曲线与逐类结果见[实验报告](report/基于目标检测的手势操控.pdf)。

## 来源与署名

手部检测与 21 点回归使用 Google 的 MediaPipe Hand Landmarker。掌型分类器、掌心映射、手势时序判断与 Windows 输入整合在本项目中实现。[MediaPipe Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)

分类器使用 Alexander Kapitanov、Andrey Makhlyarchuk、Karina Kvanchiani 等人的 HaGRID 数据，通过 Christian Mills 发布的 384p 子集取得。报告中的该数据集样例添加了框、骨架或说明，沿用 CC BY-SA 4.0。示例文件 `assets/sample_hand.jpg` 为 Jkkklll m 发布的 CC0 作品。[HaGRID](https://github.com/hukenovs/hagrid) · [384p 子集](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [示例图片来源](https://commons.wikimedia.org/wiki/File:Humans_Hand.jpg)

指向平滑实验参考 Casiez、Roussel 与 Vogel 的 [One Euro Filter](https://gery.casiez.net/1euro/)。
