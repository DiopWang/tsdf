import numpy as np
import glob
import os

# 配置
data_path = "data/rgbd-frames"
voxel_size = 0.007  # 建议改为 1cm (0.01m) 或 2cm (0.02m) 以适应大场景，否则显存会爆

def get_camera_frustum_bounds(pose_files):
    min_bound = np.array([np.inf, np.inf, np.inf])
    max_bound = np.array([-np.inf, -np.inf, -np.inf])
    
    print(f"Found {len(pose_files)} pose files. Calculating bounds...")
    
    for pose_file in pose_files:
        # 读取相机位姿 (4x4 矩阵)
        pose = np.loadtxt(pose_file)
        
        # 定义相机坐标系下的简单的视锥关键点 (单位：米)
        # 0,0,0 是相机中心，后面是成像平面大概的四个角 (假设看出去 3 米远)
        corners_cam = np.array([
            [0, 0, 0],
            [-2, -1.5, 3], [2, -1.5, 3], [2, 1.5, 3], [-2, 1.5, 3] 
        ])
        
        # 将关键点转到世界坐标系
        # P_world = T_cam2world * P_cam
        # 注意 pose.txt 通常存的是 cam2world
        corners_world = []
        for p in corners_cam:
            p_homo = np.append(p, 1)
            p_w = np.dot(pose, p_homo)[:3]
            corners_world.append(p_w)
            
        corners_world = np.array(corners_world)
        
        # 更新整体的 Min/Max
        min_bound = np.minimum(min_bound, np.min(corners_world, axis=0))
        max_bound = np.maximum(max_bound, np.max(corners_world, axis=0))

    return min_bound, max_bound

# 执行
pose_files = sorted(glob.glob(os.path.join(data_path, "*.pose.txt")))
if not pose_files:
    print("Error: No pose files found in", data_path)
else:
    min_b, max_b = get_camera_frustum_bounds(pose_files)
    
    # 增加一点 Padding (比如各方向多留 0.5 米)
    min_b -= 0.5
    max_b += 0.5
    
    # 计算需要的 grid dimensions
    extent = max_b - min_b
    dim = np.ceil(extent / voxel_size).astype(int)
    
    print("-" * 30)
    print("建议修改 demo.cu 中的参数如下：")
    print("-" * 30)
    print(f"float voxel_size = {voxel_size}f;")
    print(f"float voxel_grid_origin_x = {min_b[0]:.4f}f;")
    print(f"float voxel_grid_origin_y = {min_b[1]:.4f}f;")
    print(f"float voxel_grid_origin_z = {min_b[2]:.4f}f;")
    print(f"int voxel_grid_dim_x = {dim[0]};")
    print(f"int voxel_grid_dim_y = {dim[1]};")
    print(f"int voxel_grid_dim_z = {dim[2]};")
    print("-" * 30)
    
    total_voxels = dim[0]*dim[1]*dim[2]
    mem_gb = total_voxels * 4 / (1024**3) # float 占 4 bytes
    print(f"预计显存占用: {mem_gb:.2f} GB (仅 TSDF 数组)")
    if mem_gb > 8: # 假设你有 8G-12G 显存
        print("警告：显存占用可能过高！请考虑增大 voxel_size (例如改成 0.02f)。")