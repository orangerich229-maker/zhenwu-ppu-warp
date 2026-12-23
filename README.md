# Zhenwu PPU Warp

在真武 ZW810E 上编译 Warp，运行一个并行计算内核，再用球体落地和双指夹持检查前向物理仿真。这个社区项目面向已有 PPU SDK 的 Linux 用户。它在独立目录中构建，不会覆盖系统安装的 Warp。

Community build scripts for running Warp on Zhenwu ZW810E. The checks cover a Warp kernel, single-stream graph replay, and two headless MuJoCo Warp examples with independent CPU references.

## 运行条件

| 组件 | 验证环境 |
| --- | --- |
| 设备与系统 | 真武 ZW810E，Linux x86-64，glibc 2.35 |
| 本机工具 | 真武 PPU SDK 1.6.1，驱动 1.5.1，Bash、g++ 11.4、GNU xargs |
| Python | 3.10，NumPy 2.2.6 |
| 计算与仿真 | Warp 1.12.0，MuJoCo 3.8.0，MuJoCo Warp 3.8.0.2 |

请先通过有权使用的渠道安装匹配的真武驱动和 SDK。构建脚本使用 SDK 提供的编译器。默认从 `/usr/local/PPU_SDK/envsetup.sh` 加载环境，安装位置不同可先设置 `PPU_SDK_ROOT`。上表记录了实测组合，其他设备或版本需另行验证。

## 从零运行

```bash
git clone https://github.com/orangerich229-maker/zhenwu-ppu-warp.git
cd zhenwu-ppu-warp
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 mujoco==3.8.0
bash build.sh
bash verify.sh warp
bash verify.sh all --graph --worlds 8
```

第一条验证只用 Warp，向 512 个整数各加一次 1，再将同一张计算图回放 7 遍。每个结果都应为 8。程序要求设备名包含 `ZW810E`，并核对仿真缓冲区所在设备。首次执行会即时编译内核。

- 想在另一张卡上测试，可运行 `CUDA_VISIBLE_DEVICES=1 bash verify.sh all --graph --worlds 128`。
- 单独检查落地或夹持时，将 `all` 换成 `drop` 或 `pinch`。省略 `--graph` 会逐步调用物理引擎。开头的 Warp 内核检查始终包含计算图回放。
- 默认用两个编译进程。可设置 `JOBS` 调整并行数。重新构建请为 `PPU_BUILD_DIR` 指定一个尚不存在的目录，验证时保留同一环境变量。
- 离线构建可将 `PPU_WHEELS` 指向已下载的两个 [固定版本安装包](wheels.txt) 所在目录。构建时会验证 SHA-256。虚拟环境的 Python 依赖需另行准备。

## 如何判断结果

`verify.py` 检查每一步的仿真时间、位置和速度是否有限，以及接触与约束缓冲区的容量。两种物理测试都要发生接触。高度误差按每一步、每个并行环境分别与原生 MuJoCo 比较。任一检查失败会返回非零退出码。

| 用例 | 预期行为 | 最大允许高度差 |
| --- | --- | --- |
| 球体落地 | 球接触平面后回升，最后接近 25 mm 的球心高度 | 小于 0.1 mm |
| 双指夹持 | 高摩擦且夹紧时抬起，低摩擦或未夹紧时留在桌面 | 小于 2 mm |

夹持用例交替分配夹紧和未夹紧的控制量，分别测试 1.0 和 0.02 两个摩擦系数。每次动作持续 0.9 秒，末帧物块中心高于 105 mm 才算抬起。通过这些小例子仅说明对应测试条件成立。

**已知限制**　低摩擦夹持在 2 ms 和 1 ms 步长、8 个并行环境下均出现过大幅高度偏差。逐步执行和计算图回放都观测到这一现象，根因尚未确定。另一组金字塔摩擦锥试验还出现过非有限数值。本例使用椭圆摩擦锥，将步长减至 0.5 ms、线搜索上限设为 20 次，保持 0.9 秒动作时长和 2 mm 对照标准。请在改变步长、批量或接触参数后重复验证，不要用单次通过推断任务成功率。

## 适配内容

[构建脚本](build.sh) 在本地副本中重新编译 Warp 的原生库。[源码调整](prepare.py) 保留上游版权头，并给改动的文件加上标记。

1. 将切片参数包的聚合初始化改为顺序赋值，供本地编译器和 JIT 使用。
2. 对静态、单流计算图，按流顺序释放内存，首次回放时再上传图，跳过多流合并逻辑。
3. 构建时省去 MathDx 和 NanoVDB 体数据功能，同步调整 Python 绑定。物理示例关闭反向传播和条件图，保留求解器迭代。

此构建仅用于无渲染、单流前向计算。请勿用于多流捕获、动态图更新、自动微分或体数据处理。启动时可能报告缺少 `cuGraphicsGLRegisterBuffer`，示例不调用 OpenGL。遇到其他驱动错误请先检查 SDK 与驱动匹配情况。

## 许可与作者

项目源码按 [Apache-2.0](LICENSE) 发布。上游归属见 [NOTICE](NOTICE)。[Warp](https://github.com/NVIDIA/warp)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) 及厂商 SDK 各自适用其许可。本仓库不包含 SDK、驱动或编译产物，亦未获得厂商背书。

作者 · [欧瑞琦](https://github.com/orangerich229-maker)
