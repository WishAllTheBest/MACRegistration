# 3D 点云配准流程 (MAC + ICP)

本项目提供了一个基于 MAC（Maximal Cliques）全局配准与 ICP（Iterative Closest Point）精细配准的鲁棒点云配准工作流。支持自动尺度对齐，可高效处理跨模态（如 CT 扫描和 Kinect 采集帧）存在的单位比例不一致导致的配准失败问题。

## 1. 环境准备 (Environment Setup)

请确保 Python 环境中安装了必要的依赖库。核心包包括 `open3d`、`torch` 和 `igraph`。

您可以通过以下命令快速安装依赖：

```bash
pip install open3d numpy scipy torch igraph
```

*(注：如果存在 `requirements.txt` 文件，也可直接通过 `pip install -r requirements.txt` 安装)*

## 2. 数据文件存放位置 (Data Preparation)

本项目要求输入两个文件作为配准目标，请**放在项目的根目录**中，或者手动到代码中修改相对/绝对路径。

- **目标点云 (CT/Target)**：默认读取所在根目录下的 `head1.pcd`。
- **采集点云 (Kinect/Source)**：默认读取根目录下的 `pc_2026-04-01_21-28-34_seg.pcd`。

**数据替换方法**：打开 `macRegistration.py` 脚本，在 `main()` 函数的起始处修改如下变量：

```python
# 路径参数设置
ct_pcd_path = "head1.pcd"      # 【修改这里】术前 CT 点云路径 (Target)
kinect_pcd_path = "pc_2026-04-01_21-28-34_seg.pcd"  # 【修改这里】Kinect 采集的点云路径 (Source)
```

## 3. 使用步骤 (How to Run)

在确保数据就位和依赖安装成功的情况下，打开终端或命令行，从工作区根目录执行脚本：

```bash
python macRegistration.py
```

### 可视化交互说明
运行时，代码会利用 Open3D 依次弹出四次 3D 可视化窗口并暂停终端输出。
**你需要通过鼠标拖拽、旋转检查对齐效果无误后，手动关闭当前的可视化窗口，程序才会自动步入并计算下一个阶段。**

流程中的可视化内容包含：
1. **初期连线 (Pink & Cyan)**：展示两片点云经过统一尺度并避免重叠后的初始状态，以及初步提取的相关特征连线(红色线段)。
2. **MAC 最大团内点结构**：提取出通过几何一致性验证过的内部特征点对应集（黄球点通过黄线连通蓝球点）。
3. **MAC 全局配准结果 (Yellow & Cyan)**：呈现由特征重定位提供的基础空间配准态。
4. **ICP 精细配准结果 (Green & Cyan)**：在 MAC 基础上完成收敛微调，达到完全贴合。

## 4. 输出数据与结果 (Outputs)

所有的中间点云数据、配准矩阵以及程序在每个窗口生成的自动截图，都将生成并保存至 `results/` 目录下。
程序会用当前时间戳为每次实验新建一个独立的记录文件夹 (例如 `results/experiment_2026-04-09_12-30-00/`)，其中包含：

- `00_target_raw.pcd`: 目标点云本体备份。
- `01_source_init.pcd`: 源点云初始化配置阶段模型。
- `02_source_MAC_transformed.pcd`: MAC 阶段全局配准完毕转换后的点云。
- `03_source_ICP_transformed.pcd`: 最终配准点云模型。
- `04_final_transformation.txt`: 最终得到的 4x4 变换矩阵。
- `view_xxx.png`: 在上述流程每个停止查看节点自动留存的高清渲染全屏截图。
