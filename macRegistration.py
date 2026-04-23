import open3d as o3d
import numpy as np
import copy
from scipy.spatial import cKDTree
import time
import torch
import os
import json
from datetime import datetime

try:
    import igraph
except ImportError:
    print("错误: 找不到 igraph 库。请通过 pip install igraph 安装。")
    exit(1)

# 移除 pyk4a 相关导入和采集函数，只保留配准逻辑

def preprocess_point_cloud(pcd, voxel_size):
    """预处理：下采样，计算法线与 FPFH"""
    print(f"==> 点云预处理 (下采样 voxel_size={voxel_size})")
    pcd_down = pcd.voxel_down_sample(voxel_size)
    
    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    pcd_down.orient_normals_towards_camera_location(pcd_down.get_center())
    
    radius_feature = voxel_size * 5
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    return pcd_down, pcd_fpfh


def extract_fpfh_correspondences(source_fpfh, target_fpfh, source_pcd, target_pcd, max_corrs=10000):
    """提取 FPFH 特征对应点，返回对应的 numpy 数组。"""
    print("==> 正在估计对应点对 (Correspondences)...")
    source_fpfh_np = np.array(source_fpfh.data).T 
    target_fpfh_np = np.array(target_fpfh.data).T

    tree = cKDTree(target_fpfh_np)
    distances, indices = tree.query(source_fpfh_np)
    
    corrs_A = np.asarray(source_pcd.points)
    corrs_B = np.asarray(target_pcd.points)[indices]
    
    # 限制对应点数量防止显存溢出
    if len(corrs_A) > max_corrs:
        rand_idx = np.random.choice(len(corrs_A), max_corrs, replace=False)
        corrs_A = corrs_A[rand_idx]
        corrs_B = corrs_B[rand_idx]
        
    print(f"共用于 MAC 的 FPFH 对应点数量: {corrs_A.shape[0]}")
    return corrs_A, corrs_B

def align_scale(source_pcd, target_pcd):
    """
    鲁棒地检测并统一两个点云的尺度大小。
    解决因设备单位不同（例如米制m和毫米制mm造成的~1000倍差异）导致配准失败的问题。
    """
    def get_robust_scale(pcd):
        pts = np.asarray(pcd.points)
        if len(pts) == 0: return 1.0
        center = np.median(pts, axis=0) # 采用中位数作为中心，抗早点干扰
        distances = np.linalg.norm(pts - center, axis=1)
        return np.percentile(distances, 90) # 使用 90% 分位数的距离作为特征尺度，避免离群点影响

    target_scale = get_robust_scale(target_pcd)
    source_scale = get_robust_scale(source_pcd)
    scale_ratio = target_scale / source_scale
    
    print(f"\n[尺度评估与自动对齐]")
    print(f"  目标点云(CT)特征尺度: {target_scale:.4f}")
    print(f"  源点云(Kinect)特征尺度: {source_scale:.4f}")
    print(f"  尺度比例 (Target/Source): {scale_ratio:.4f}")
    
    # 差异显著时进行缩放
    if scale_ratio > 1.5 or scale_ratio < 0.67:
        # 如果比例靠近1000或0.001，可能是常见的 m/mm 单位混淆，硬截断到1000/0.001
        if 800 < scale_ratio < 1200:
            scale_ratio = 1000.0
            print("  ==> 推测存在 m 与 mm 的单位差异(1000倍)")
        elif 0.0008 < scale_ratio < 0.0012:
            scale_ratio = 0.001
            print("  ==> 推测存在 mm 与 m 的单位差异(0.001倍)")
            
        print(f"  ==> 正在将源点云缩放 {scale_ratio:.4f} 倍，以对齐目标点云...")
        source_pcd.scale(scale_ratio, center=source_pcd.get_center())
    else:
        print("  ==> 两个点云尺度一致，无需在此步进行缩放调整。")
    return scale_ratio

# ---------------- MAC 算法核模块 ----------------
def integrate_trans(R, t):
    if len(R.shape) == 3:
        if isinstance(R, torch.Tensor):
            trans = torch.eye(4)[None].repeat(R.shape[0], 1, 1).to(R.device)
        else:
            trans = np.eye(4)[None]
        trans[:, :3, :3] = R
        trans[:, :3, 3:4] = t.view([-1, 3, 1])
    else:
        if isinstance(R, torch.Tensor):
            trans = torch.eye(4).to(R.device)
        else:
            trans = np.eye(4)
        trans[:3, :3] = R
        trans[:3, 3:4] = t
    return trans

def transform(pts, trans):
    if len(pts.shape) == 3:
        trans_pts = torch.einsum('bnm,bmk->bnk', trans[:, :3, :3],
                                 pts.permute(0, 2, 1)) + trans[:, :3, 3:4]
        return trans_pts.permute(0, 2, 1)
    else:
        trans_pts = torch.einsum('nm,mk->nk', trans[:3, :3], pts.T) + trans[:3, 3:4]
        return trans_pts.T

def rigid_transform_3d(A, B, weights=None, weight_threshold=0):
    bs = A.shape[0]
    if weights is None:
        weights = torch.ones_like(A[:, :, 0])
    weights[weights < weight_threshold] = 0

    centroid_A = torch.sum(A * weights[:, :, None], dim=1, keepdim=True) / (
            torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6)
    centroid_B = torch.sum(B * weights[:, :, None], dim=1, keepdim=True) / (
            torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6)

    Am = A - centroid_A
    Bm = B - centroid_B

    Weight = torch.diag_embed(weights)
    H = Am.permute(0, 2, 1) @ Weight @ Bm

    U, S, Vt = torch.svd(H.cpu())
    U, S, Vt = U.to(weights.device), S.to(weights.device), Vt.to(weights.device)
    delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
    eye = torch.eye(3)[None, :, :].repeat(bs, 1, 1).to(A.device)
    eye[:, -1, -1] = delta_UV
    R = Vt @ eye @ U.permute(0, 2, 1)
    t = centroid_B.permute(0, 2, 1) - R @ centroid_A.permute(0, 2, 1)
    return integrate_trans(R, t)

def solve_mac(src_pts_np, tgt_pts_np, voxel_size):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src_pts = torch.from_numpy(src_pts_np).float().to(device)
    tgt_pts = torch.from_numpy(tgt_pts_np).float().to(device)
    
    threshold = voxel_size * 2.0 
    
    # 构建 Compatibility Graph 
    src_dist = torch.cdist(src_pts, src_pts)
    tgt_dist = torch.cdist(tgt_pts, tgt_pts)
    cross_dis = torch.abs(src_dist - tgt_dist)
    
    FCG = torch.clamp(1 - cross_dis ** 2 / threshold ** 2, min=0)
    FCG = FCG - torch.diag_embed(torch.diag(FCG))
    FCG[FCG < 0.99] = 0
    SCG = torch.matmul(FCG, FCG) * FCG

    SCG_np = SCG.cpu().numpy()
    
    graph = igraph.Graph.Adjacency((SCG_np > 0).tolist())
    graph.es['weight'] = SCG_np[SCG_np.nonzero()]
    graph.to_undirected()
    
    macs = graph.maximal_cliques(min=3)
    if len(macs) == 0:
        return np.eye(4), []
        
    clique_weight = np.zeros(len(macs), dtype=float)
    for ind in range(len(macs)):
        mac = list(macs[ind])
        if len(mac) >= 3:
            for i in range(len(mac)):
                for j in range(i + 1, len(mac)):
                    clique_weight[ind] += SCG_np[mac[i], mac[j]]

    clique_ind_of_node = np.ones(src_pts_np.shape[0], dtype=int) * -1
    max_clique_weight = np.zeros(src_pts_np.shape[0], dtype=float)
    max_size = 3
    for ind in range(len(macs)):
        mac = list(macs[ind])
        weight = clique_weight[ind]
        if weight > 0:
            for i in range(len(mac)):
                if weight > max_clique_weight[mac[i]]:
                    max_clique_weight[mac[i]] = weight
                    clique_ind_of_node[mac[i]] = ind
                    max_size = max(len(mac), max_size)

    filtered_clique_ind = list(set(clique_ind_of_node))
    if -1 in filtered_clique_ind:
        filtered_clique_ind.remove(-1)
    
    if len(filtered_clique_ind) == 0:
        return np.eye(4), []
    
    group = [[] for _ in range(3, max_size + 1)]
    for ind in filtered_clique_ind:
        mac = list(macs[ind])
        group[len(mac) - 3].append(ind)

    tensor_list_A, tensor_list_B = [], []
    for i in range(len(group)):
        if len(group[i]) == 0: continue
        batch_A = src_pts[list(macs[group[i][0]])][None]
        batch_B = tgt_pts[list(macs[group[i][0]])][None]
        for j in range(1, len(group[i])):
            mac = list(macs[group[i][j]])
            src_corr = src_pts[mac][None]
            tgt_corr = tgt_pts[mac][None]
            batch_A = torch.cat((batch_A, src_corr), 0)
            batch_B = torch.cat((batch_B, tgt_corr), 0)
        tensor_list_A.append(batch_A)
        tensor_list_B.append(batch_B)

    max_score = 0
    final_trans = torch.eye(4).to(device)
    best_mac = []
    if len(tensor_list_A) == 0: return np.eye(4), []
        
    for i in range(len(tensor_list_A)):
        trans = rigid_transform_3d(tensor_list_A[i], tensor_list_B[i])
        pred_tgt = transform(src_pts[None], trans)
        L2_dis = torch.norm(pred_tgt - tgt_pts[None], dim=-1)
        MAE_score = torch.div(torch.sub(threshold, L2_dis), threshold)
        MAE_score = torch.sum(MAE_score * (L2_dis < threshold), dim=-1)
        
        max_batch_score_ind = MAE_score.argmax(dim=-1)
        max_batch_score = MAE_score[max_batch_score_ind]
        if max_batch_score > max_score:
            max_score = max_batch_score
            final_trans = trans[max_batch_score_ind]
            best_mac = list(macs[group[i][max_batch_score_ind]])

    return final_trans.cpu().numpy(), best_mac


# ---------------- 统一的高级显示与保存模块 ----------------
def visualize_and_save(geometries, window_name, save_path=None):
    """
    负责在一个窗口中进行可视化渲染并保存图片
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=1600, height=900)
    for geom in geometries:
        vis.add_geometry(geom)
    
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0, 0, 0])
    opt.point_size = 2.0
    opt.line_width = 1.0
    
    print(f"\n>>>> 正在显示：【{window_name}】")
    print("提示：你可以用鼠标旋转查看，看完后请直接关闭弹出窗口以继续下一步...")
    vis.run()
    
    if save_path:
        vis.capture_screen_image(save_path)
        print(f"      [截图已保存至: {save_path}]")
        
    vis.destroy_window()

def create_experiment_folder():
    """创建每次运行时的独占结果文件夹"""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    dir_name = os.path.join("results", f"experiment_{timestamp}")
    os.makedirs(dir_name, exist_ok=True)
    print(f"\n[本次实验结果将保存在: {dir_name}]")
    return dir_name

def main():
    res_dir = create_experiment_folder()
    
    # ---------------- 1. 加载数据 ----------------
    # 路径参数设置
    ct_pcd_path = "head1.pcd"      # 术前 CT 点云路径 (Target)
    kinect_pcd_path = "pc_2026-04-01_21-28-34_seg.pcd"  # Kinect 采集的点云路径 (Source)

    print(f"正在加载目标点云 (CT数据): {ct_pcd_path}")
    try:
        target_pcd = o3d.io.read_point_cloud(ct_pcd_path)
        if target_pcd.is_empty():
            raise FileNotFoundError(f"无法读取或点云为空: {ct_pcd_path}")
    except Exception as e:
        print(f"CT数据读取失败: {e}")
        return

    print(f"正在加载源点云 (Kinect采集): {kinect_pcd_path}")
    try:
        source_pcd = o3d.io.read_point_cloud(kinect_pcd_path)
        if source_pcd.is_empty():
            print(f"警告: 源点云 {kinect_pcd_path} 不存在或为空，将生成模拟数据用于演示。")
            source_pcd = copy.deepcopy(target_pcd).translate([0.6, 0.2, 0.4])
            R_mat = target_pcd.get_rotation_matrix_from_xyz((np.pi/8, np.pi/6, 0.0))
            source_pcd.rotate(R_mat, center=(0, 0, 0))
    except Exception as e:
        print(f"源点云读取异常: {e}")
        return

    # 进行自动判断尺度与匹配（例如 CT的mm 和 Kinect的m）
    scale_ratio = align_scale(source_pcd, target_pcd)

    # => 需求3: 若两个点云的初始位置过于一致，人为对源点云做位移变换，避免重叠造成连线混乱并展示初始相对位置
    center_source = source_pcd.get_center()
    center_target = target_pcd.get_center()
    dist = np.linalg.norm(center_source - center_target)
    
    bbox = target_pcd.get_max_bound() - target_pcd.get_min_bound()
    max_dim = np.max(bbox)
    
    if dist < 0.5 * max_dim:
        offset = np.array([max_dim * 1.5, 0.0, 0.0])
        source_pcd.translate(offset)
        print(f"\n[提示] 检测到初始点云位置重叠或极近，已对源点云进行人工特征偏移：{offset}，以便验证配准鲁棒性与清晰展示。")

    # => 需求2: 统一各阶段的配色，确保同一窗口内点云颜色必须不同
    target_viz_color = [0, 0.65, 0.9]   # 青色(Cyan): 目标CT点云 (固定背景参考不变)
    source_init_color = [1, 0.2, 0.8]   # 亮粉色(Pink/Magenta): 初始状态的源点云
    source_mac_color = [1, 0.8, 0]      # 黄橙色(Yellow): MAC配准后的源点云
    source_icp_color = [0, 1, 0]        # 绿色(Green): ICP最终配准的源点云
    
    target_pcd.paint_uniform_color(target_viz_color)
    o3d.io.write_point_cloud(os.path.join(res_dir, "00_target_raw.pcd"), target_pcd)

    # ---------------- 2. 数据预处理 ----------------
    # 核心修复1：放弃硬编码的体素尺寸！根据目标点云的实际物理边长，动态生成自适应的尺度。
    # 如果你的点云处于"毫米(mm)"量级，包围盒是250mm，那0.02mm就是找不到邻域的。取模型整体的2.5%最为健康。
    voxel_size = max_dim * 0.025
    if voxel_size < 1e-5:
        voxel_size = 0.02
        
    print(f"\n[预处理] 动态分析对象尺寸，对象最大对角尺寸={max_dim:.3f}，动态生成 voxel_size={voxel_size:.4f}")
    t0_prep = time.time()
    source_down, source_fpfh = preprocess_point_cloud(source_pcd, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target_pcd, voxel_size)
    print(f"-> 预处理耗时: {time.time() - t0_prep:.3f} 秒")

    # ---------------- 3. 初步连线展示 ----------------
    src_pts, tgt_pts = extract_fpfh_correspondences(source_fpfh, target_fpfh, source_down, target_down)
    
    source_init_viz = copy.deepcopy(source_pcd)
    source_init_viz.paint_uniform_color(source_init_color)
    target_init_viz = copy.deepcopy(target_pcd)
    
    o3d.io.write_point_cloud(os.path.join(res_dir, "01_source_init.pcd"), source_init_viz)

    # 随机挑最多200条线以防看不清
    sample_size = min(77, len(src_pts))
    idx = np.random.choice(len(src_pts), sample_size, replace=False)
    
    # => 需求1: 修复并清晰展示相关点连线 (此时源点云已被平移，连线会穿过空间连接特征点，不再是杂乱的一团)
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.vstack((src_pts[idx], tgt_pts[idx])))
    line_set.lines = o3d.utility.Vector2iVector(np.array([[i, i + sample_size] for i in range(sample_size)]))
    line_set.colors = o3d.utility.Vector3dVector(np.tile([1, 0, 0], (sample_size, 1))) # 红色连线显得更清楚

    visualize_and_save([source_init_viz, target_init_viz, line_set], 
                       "步骤1/3 初始位置及特征对应连线 (粉色:初始源点云 青色:目标CT)", 
                       os.path.join(res_dir, "view_01_initial_matching.png"))
    
    # ---------------- 4. 全局配准 (MAC) ----------------
    print("\n[开始 MAC 全局配准]")
    t0_mac = time.time()
    trans_mac, best_mac = solve_mac(src_pts, tgt_pts, voxel_size)
    t1_mac = time.time()
    
    distance_threshold = voxel_size * 2.5
    eval_mac = o3d.pipelines.registration.evaluate_registration(source_down, target_down, distance_threshold, trans_mac)
    
    print(f"-> MAC 配准耗时: {t1_mac - t0_mac:.3f} 秒")
    print(f"-> MAC 变换矩阵:\n{trans_mac}")
    print(f"-> MAC 目标配准适应度(Fitness): {eval_mac.fitness:.4f}")
    print(f"-> MAC 均方根误差(RMSE): {eval_mac.inlier_rmse:.4f}")
    print(f"-> MAC 提取的最大团内点(Inliers)数量: {len(best_mac)}")

    # => 需求: 单独提取并展示最大团内点及连线
    if len(best_mac) > 0:
        mac_line_set = o3d.geometry.LineSet()
        mac_src_pts = src_pts[best_mac]
        mac_tgt_pts = tgt_pts[best_mac]
        mac_line_set.points = o3d.utility.Vector3dVector(np.vstack((mac_src_pts, mac_tgt_pts)))
        mac_line_set.lines = o3d.utility.Vector2iVector(np.array([[i, i + len(best_mac)] for i in range(len(best_mac))]))
        mac_line_set.colors = o3d.utility.Vector3dVector(np.tile([1, 1, 0], (len(best_mac), 1))) # 黄颜色连线表示团
        
        clique_spheres = []
        sphere_radius = max_dim * 0.015
        for pt in mac_src_pts:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
            sphere.translate(pt)
            sphere.paint_uniform_color([1, 0.8, 0])
            clique_spheres.append(sphere)
        for pt in mac_tgt_pts:
            sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
            sphere.translate(pt)
            sphere.paint_uniform_color([0, 0.8, 1])
            clique_spheres.append(sphere)
            
        visualize_and_save([source_init_viz, target_init_viz, mac_line_set] + clique_spheres, 
                           f"步骤 1.5/4 MAC 最大团(Inliers)结构 {len(best_mac)}对点提取", 
                           os.path.join(res_dir, "view_01.5_mac_clique.png"))
    
    source_mac_viz = copy.deepcopy(source_pcd).transform(trans_mac)
    source_mac_viz.paint_uniform_color(source_mac_color) 
    
    o3d.io.write_point_cloud(os.path.join(res_dir, "02_source_MAC_transformed.pcd"), source_mac_viz)
    visualize_and_save([source_mac_viz, target_init_viz], 
                       "步骤2/3 MAC 全局配准结果 (黄色:MAC配准后点云 青色:目标CT)", 
                       os.path.join(res_dir, "view_02_mac_registration.png"))
    
    # ---------------- 5. 精细配准 (ICP) ----------------
    print("\n[开始 ICP 精细配准]")
    # 核心修复2：加大距离阈值容差。如果MAC将源放到目标附近，但可能有误差，需要大口径的ICP进行抓取
    t0_icp = time.time()
    icp_threshold = max_dim * 0.1 # 最大范围宽容度10%
    icp_sol = o3d.pipelines.registration.registration_icp(
        source_down, target_down, icp_threshold, trans_mac,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=150)
    )
    t1_icp = time.time()
    trans_icp = icp_sol.transformation
    
    print(f"-> ICP配准耗时: {t1_icp - t0_icp:.3f} 秒")
    print(f"-> ICP最终变换矩阵:\n{trans_icp}")
    print(f"-> ICP目标配准适应度(Fitness): {icp_sol.fitness:.4f}")
    print(f"-> ICP均方根误差(RMSE): {icp_sol.inlier_rmse:.4f}")
    
    source_icp_viz = copy.deepcopy(source_pcd).transform(trans_icp)
    source_icp_viz.paint_uniform_color(source_icp_color)
    
    o3d.io.write_point_cloud(os.path.join(res_dir, "03_source_ICP_transformed.pcd"), source_icp_viz)
    np.savetxt(os.path.join(res_dir, "04_final_transformation.txt"), trans_icp)
    
    visualize_and_save([source_icp_viz, target_init_viz], 
                       "步骤3/3 ICP 精细配准最终结果 (绿色:最终效果 青色:目标CT)", 
                       os.path.join(res_dir, "view_03_icp_registration.png"))
                       
    print("\n配准管线执行完毕！所有中间数据、截图及最终变换矩阵已保存至:", res_dir)

if __name__ == "__main__":
    main()
