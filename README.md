# 水墨国画物理仿真与真机矢量绘画引擎

> **真机绘画严格约束 × 宣纸湿度场与侧锋皴擦仿真 × 多画幅可扩展母题架构**

本仓库是从原「心境书签」项目**删繁就简**重构而来的核心国画引擎。剥离了量子优化、蓝牙打印机、心理问卷、大模型与展台音频等外围业务，聚焦于两件事：
1. **高保真宣纸水墨物理仿真**：支持中锋圆笔、侧锋/卧笔椭圆足迹（`tilt` / `azimuth`）、笔毫分叉与纸纹飞白、宣纸湿度场（`wetness`）毛细渗化与湿中湿破墨/撞色、以及矿植物国画色盘。
2. **真机严格可执行矢量轨迹**：画面中每一处可见笔墨都严格对应一条物理可执行的 `BrushStroke`（含毫米坐标、压感 `press`、倾角 `tilt`、朝向 `azimuth`、蓄墨/蘸墨 `load`/`reach`/`dip`、洗笔信号 `wash_before`），经过安全框/孔位裁切与纯本地毫秒级路径排程后可直接导出为机械臂轨迹 JSON。

---

## 一、核心目录结构

```text
.
├── main.py                      # 统一 CLI 入口（渲染 / 书签 / 图鉴 / 基准测试 / 本地工作台 / MuJoCo 3D 仿真与网页查看）
├── requirements.txt             # 依赖 numpy, opencv-python, Pillow, mujoco>=4.1.0, scipy>=1.16.0（MP4 导出需 FFmpeg）
├── assets/
│   ├── seals/                   # 12 枚真实篆刻印章透明原图
│   └── robots/xarm7/            # 首次运行自动从 mujoco_menagerie 缓存（已 gitignore）；另支持内置 parametric 7 轴臂回退
├── src/
│   ├── ink_engine/              # 【内核】水墨仿真与真机物理约束层
│   │   ├── palette.py           # 真机6色 + 扩展传统国画矿/植物色盘 + 墨分五色
│   │   ├── brush.py             # BrushSpec、BrushStroke IR、笔法曲线与压力包络
│   │   ├── canvas.py            # XuanCanvas：256×256可平铺纹理、湿度场、侧锋/飞白/破墨渲染
│   │   ├── constraints.py       # guard_strokes 安全围栏、续航补蘸、真机前置体检
│   │   └── planner.py           # 纯本地由浅入深+骨架优先+可逆2-opt排程器与JSON导出
│   ├── motifs/                  # 【母题库】无全局状态、局部坐标系化 33 种母题
│   │   ├── base.py              # Transform2D 仿射摆放与 MotifStyle 风格配置
│   │   ├── primitives.py        # 重建竹节/风枝/竹叶/燕子/红日原语 + 侧锋皴擦 cun_stroke
│   │   ├── sky.py               # 8 种天色（夕阳、明月、流云、朝霞、新月、星斗、细雨、虹）
│   │   ├── plants.py            # 9 种植物（竹、兰、梅、芦苇、柳、松、荷、紫藤、菊）
│   │   ├── creatures.py         # 7 种小生灵（燕子、红蜻蜓、蝴蝶、归鸟、游鱼、鹤、萤火）
│   │   ├── ground.py            # 9 种地景（石、小亭、小舟、茶具、灯笼、涟漪、小桥、油纸伞、茅屋）
│   │   └── registry.py          # 统一注册表（兼容简繁体别名）
│   ├── composition/             # 【构图层】多画幅规格与声明式场景编排
│   │   ├── canvas_spec.py       # 书签(54.5×173)、斗方(220×220)、立轴(180×360)、横幅(380×150)
│   │   ├── scene.py             # Scene & Placement：构图 → 排程 → 安全校验 → 渲染闭环
│   │   └── presets.py           # 书签布局及斗方/立轴/横幅大画幅示范
│   ├── sim_mujoco/              # 【三维物理仿真】MuJoCo 4.1.0 七轴机械臂 + 柔性毛笔闭环着墨
│   │   ├── robot_assets.py      # xArm7 MJCF/STL 自动下载缓存与零依赖参数化 7 轴臂回退
│   │   ├── scene_builder.py     # 四画幅宣纸桌台、砚盘/洗笔盂/海绵布局、8-DOF 柔性毛笔装配与动态纹理映射
│   │   ├── ik_controller.py     # 7 轴冗余阻尼最小二乘 IK + 洗笔/蘸墨/运笔状态机
│   │   └── runner.py            # 500 Hz 物理↔XuanCanvas 闭环着墨、FFmpeg H.264 MP4 离屏录制与 MuJoCo 4.1.0 Filament WASM 网页端实时查看器
│   └── studio/                  # 【工作台】极简本地预览、逐笔运笔回放、MuJoCo 3D 视频与轨迹导出
│       ├── server.py
│       └── static/index.html
└── tests/
    ├── test_engine.py           # 物理不变量、并发确定性、全母题与导出校验测试
    └── test_sim_mujoco.py       # MuJoCo 4.1.0 场景编译、IK 可达性、闭环着墨与 WebViewer 测试
```

---

## 二、快速上手

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 启动本地仿真与运笔回放工作台
```bash
python main.py serve --port 8080
# 浏览器访问 http://127.0.0.1:8080/（内置「MuJoCo 3D 视频」标签页，支持一键 MP4 录制与 MuJoCo 3D 网页端启动）
```

### 3. MuJoCo 4.1.0 三维机械臂物理仿真（MP4 / 网页端 3D 查看）
```bash
# 离屏 500 Hz 物理闭环仿真并导出 H.264 MP4（需系统 PATH 中有 ffmpeg）
python main.py sim --bookmark 夕阳 竹 燕子 小舟 --seed 1 --out out/sim_bm.mp4

# 大尺幅立轴示范仿真（可指定视角 --camera desk_hero|paper_top|brush_closeup）
python main.py sim --preset scroll_v --seed 1 --max-strokes 40 --camera desk_hero --out out/sim_scroll_v.mp4

# 启动 MuJoCo 4.1.0 原生 Filament WASM 网页端 3D 实时查看器
python main.py sim --bookmark 夕阳 竹 燕子 小舟 --web --port 8090

# 支持切换内置参数化 7 轴臂或自定义 MJCF 模型
python main.py sim --bookmark 夕阳 竹 --robot parametric --out out/sim_param.mp4
python main.py sim --bookmark 夕阳 竹 --robot-xml path/to/custom_arm.xml --out out/sim_custom.mp4
```

### 4. 命令行渲染与真机轨迹导出
```bash
# 渲染自定义书签（高保真湿画仿真）
python main.py bookmark 夕阳 竹 燕子 小舟 --seed 1 --out out/bm_wet.png --export-json out/bm_wet.json

# 渲染真机单原液兼容模式（flat）
python main.py bookmark 夕阳 竹 燕子 小舟 --seed 1 --flat --out out/bm_flat.png

# 渲染大尺幅立轴 / 斗方 / 横幅示范
python main.py render --preset scroll_v --seed 1 --out out/scroll_v.png --export-json out/scroll_v.json
python main.py render --preset square --seed 1 --out out/square.png
python main.py render --preset scroll_h --seed 1 --out out/scroll_h.png

# 生成全 33 种母题图鉴拼图
python main.py catalog --out out/catalog

# 运行性能与安全校验基准测试
python main.py bench
```

### 5. 运行自动化测试
```bash
python -m unittest discover -s tests -v
```
