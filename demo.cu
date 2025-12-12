#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include "utils.hpp"

// CUDA 核函数：根据深度图像整合 TSDF（截断符号距离场）体素网格
// 该函数在 GPU 上并行运行，每个线程负责处理体素网格中的一部分（通常是一行）
__global__
void Integrate(float * cam_K, float * cam2base, cudaTextureObject_t depth_tex , float *color_im, // 新增：颜色图
               int im_height, int im_width, int voxel_grid_dim_x, int voxel_grid_dim_y, int voxel_grid_dim_z,
               float voxel_grid_origin_x, float voxel_grid_origin_y, float voxel_grid_origin_z, float voxel_size, float trunc_margin,
               float * voxel_grid_TSDF, float * voxel_grid_weight, float *voxel_grid_color) { // 新增：颜色体素

  // 计算当前线程对应的体素网格索引 (Z, Y)
  // blockIdx.x 对应 grid 的 Z 轴索引
  // threadIdx.x 对应 grid 的 Y 轴索引
  int pt_grid_z = blockIdx.x;
  int pt_grid_y = threadIdx.x;

  const float color_const = 256.0f * 256.0f;

  // 遍历 X 轴方向上的每一个体素
  for (int pt_grid_x = 0; pt_grid_x < voxel_grid_dim_x; ++pt_grid_x) {

    // 1. 坐标转换：将体素中心从“网格坐标系”转换到“基准相机坐标系 (Base Frame)”
    // Base Frame 通常是第一帧相机的位姿
    float pt_base_x = voxel_grid_origin_x + pt_grid_x * voxel_size;
    float pt_base_y = voxel_grid_origin_y + pt_grid_y * voxel_size;
    float pt_base_z = voxel_grid_origin_z + pt_grid_z * voxel_size;

    // 2. 坐标转换：从“基准相机坐标系”转换到“当前帧相机坐标系”
    // 使用传入的 cam2base 变换矩阵 (这里实际用的是 base2cam，即 cam2base 的逆变换)
    // 变换公式: P_cam = R * P_base + t
    float tmp_pt[3] = {0};
    tmp_pt[0] = pt_base_x - cam2base[0 * 4 + 3];
    tmp_pt[1] = pt_base_y - cam2base[1 * 4 + 3];
    tmp_pt[2] = pt_base_z - cam2base[2 * 4 + 3];
    // 旋转变换
    float pt_cam_x = cam2base[0 * 4 + 0] * tmp_pt[0] + cam2base[1 * 4 + 0] * tmp_pt[1] + cam2base[2 * 4 + 0] * tmp_pt[2];
    float pt_cam_y = cam2base[0 * 4 + 1] * tmp_pt[0] + cam2base[1 * 4 + 1] * tmp_pt[1] + cam2base[2 * 4 + 1] * tmp_pt[2];
    float pt_cam_z = cam2base[0 * 4 + 2] * tmp_pt[0] + cam2base[1 * 4 + 2] * tmp_pt[1] + cam2base[2 * 4 + 2] * tmp_pt[2];

    // 如果点在相机后面 (Z <= 0)，则无法在该帧中被观测到，跳过
    if (pt_cam_z <= 0)
      continue;

    // 3. 投影：将当前帧相机坐标系下的 3D 点投影到 2D 图像平面 (像素坐标)
    // 使用相机内参矩阵 K:
    // u = fx * (x / z) + cx
    // v = fy * (y / z) + cy
    int pt_pix_x = roundf(cam_K[0 * 3 + 0] * (pt_cam_x / pt_cam_z) + cam_K[0 * 3 + 2]);
    int pt_pix_y = roundf(cam_K[1 * 3 + 1] * (pt_cam_y / pt_cam_z) + cam_K[1 * 3 + 2]);
    
    // 检查像素坐标是否在图像范围内
    if (pt_pix_x < 0 || pt_pix_x >= im_width || pt_pix_y < 0 || pt_pix_y >= im_height)
      continue;

    // 4. 获取深度值：读取当前像素位置的深度测量值
    float depth_val = tex2D<float>(depth_tex, (float)pt_pix_x + 0.5f, (float)pt_pix_y + 0.5f);
    // float depth_val = depth_im[pt_pix_y * im_width + pt_pix_x];
    if (depth_val <= 0 || depth_val > 6)// 过滤无效的深度值(小于等于0或太远)
      continue;

    // 5. 计算SDF(Signed Distance Function)：测量值与体素深度的差
    // diff > 0: 体素在表面之前 (空闲空间)
    // diff < 0: 体素在表面之后 (物体内部)
    float diff = depth_val - pt_cam_z;

    // 如果 diff 小于负的截断阈值，说明体素在表面之后很远的地方，
    // 我们认为这个测量值对该体素没有贡献（可能是在物体内部或被遮挡），跳过
    if (diff <= -trunc_margin)
      continue;

    // 6. 融合 (Integration)：更新 TSDF 值
    // 计算当前体素的一维线性索引
    int volume_idx = pt_grid_z * voxel_grid_dim_y * voxel_grid_dim_x + pt_grid_y * voxel_grid_dim_x + pt_grid_x;
    
    // 归一化距离并截断 (Truncated SDF)
    // dist 范围在 [-1, 1] 之间
    float dist = fmin(1.0f, diff / trunc_margin);
    
    // 加权平均更新 TSDF
    // TSDF_new = (TSDF_old * weight_old + dist * 1.0) / (weight_old + 1.0)
    float weight_old = voxel_grid_weight[volume_idx];
    float weight_new = weight_old + 1.0f;
    voxel_grid_weight[volume_idx] = weight_new;
    voxel_grid_TSDF[volume_idx] = (voxel_grid_TSDF[volume_idx] * weight_old + dist) / weight_new;

    // Integrate color（和 python 版逻辑保持一致）
    if (color_im != nullptr && voxel_grid_color != nullptr) {
      float old_color = voxel_grid_color[volume_idx];
      float old_b = floorf(old_color / color_const);
      float old_g = floorf((old_color - old_b * color_const) / 256.0f);
      float old_r = old_color - old_b * color_const - old_g * 256.0f;

      float new_color = color_im[pt_pix_y * im_width + pt_pix_x];
      float new_b = floorf(new_color / color_const);
      float new_g = floorf((new_color - new_b * color_const) / 256.0f);
      float new_r = new_color - new_b * color_const - new_g * 256.0f;

      new_b = fminf(255.0f,
                    roundf((old_b * weight_old + new_b) / weight_new));
      new_g = fminf(255.0f,
                    roundf((old_g * weight_old + new_g) / weight_new));
      new_r = fminf(255.0f,
                    roundf((old_r * weight_old + new_r) / weight_new));

      voxel_grid_color[volume_idx] =
          new_b * color_const + new_g * 256.0f + new_r;
    }
  }
}

// 主函数：加载深度图和位姿数据，生成 TSDF 体素网格 (默认 5m x 5m x 5m, 1cm 分辨率)
// 整个网格是相对于第一帧相机坐标系对齐的 (称为 Base Frame)
int main(int argc, char * argv[]) {

  // 相机内参文件路径
  std::string cam_K_file = "data/camera-intrinsics.txt";

  // 包含 RGB-D 帧和相机位姿文件的文件夹路径
  std::string data_path = "data/rgbd-frames";
  int base_frame_idx = 0;    // 基准帧索引 (定义世界坐标系的原点)
  int first_frame_idx = 0;   // 开始处理的第一帧索引
  float num_frames = 1000;       // 要处理的总帧数

  // 变量声明
  float cam_K[3 * 3];       // 相机内参矩阵
  float base2world[4 * 4];  // 基准帧到世界的变换矩阵
  float cam2base[4 * 4];    // 当前帧到基准帧的变换矩阵 (相对位姿)
  float cam2world[4 * 4];   // 当前帧到世界的变换矩阵
  int im_width = 640;
  int im_height = 480;
  float depth_im[im_height * im_width]; // 深度图数据缓冲区
  float color_im[im_height * im_width]; // 彩色图数据缓冲区

  // 体素网格参数 (修改这些参数可以改变重建范围和分辨率)
  // 这里的设置将覆盖范围扩大约 2 倍 (从 3m 增加到 ~6m)，通过降低分辨率实现
  float voxel_grid_origin_x = -5.2689f; // 扩大原点偏移
  float voxel_grid_origin_y = -3.3039f;
  float voxel_grid_origin_z = -0.2034f; // Z轴也给一点负偏移，防止相机背后的物体被切
  float voxel_size = 0.007f;         // 6mm
  float trunc_margin = voxel_size * 5; 
  int voxel_grid_dim_x = 1308;        // 保持维度不变，显存占用不变
  int voxel_grid_dim_y = 923;
  int voxel_grid_dim_z = 799;

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  float total_kernel_time = 0;

  // 允许通过命令行参数覆盖上述默认参数
  if (argc > 1) {
    cam_K_file = argv[1];
    data_path = argv[2];
    base_frame_idx = atoi(argv[3]);
    first_frame_idx = atoi(argv[4]);
    num_frames = atof(argv[5]);
    voxel_grid_origin_x = atof(argv[6]);
    voxel_grid_origin_y = atof(argv[7]);
    voxel_grid_origin_z = atof(argv[8]);
    voxel_size = atof(argv[9]);
    trunc_margin = atof(argv[10]);
  }

  // 1. 读取相机内参
  std::vector<float> cam_K_vec = LoadMatrixFromFile(cam_K_file, 3, 3);
  std::copy(cam_K_vec.begin(), cam_K_vec.end(), cam_K);

  // 2. 读取基准帧 (Base Frame) 的位姿
  std::ostringstream base_frame_prefix;
  base_frame_prefix << std::setw(6) << std::setfill('0') << base_frame_idx;
  std::string base2world_file = data_path + "/frame-" + base_frame_prefix.str() + ".pose.txt";
  std::vector<float> base2world_vec = LoadMatrixFromFile(base2world_file, 4, 4);
  std::copy(base2world_vec.begin(), base2world_vec.end(), base2world);

  // 计算基准帧位姿的逆矩阵 (World -> Base)
  // 用于后续计算每一帧相对于 Base Frame 的位姿
  float base2world_inv[16] = {0};
  invert_matrix(base2world, base2world_inv);

  // 3. 初始化体素网格 (Host 端内存)
  // TSDF 值初始化为 1.0 (表示空闲/未观测)
  // 权重初始化为 0
  float * voxel_grid_TSDF = new float[voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z];
  float * voxel_grid_weight = new float[voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z];
  float * voxel_grid_color = new float[voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z];
  for (int i = 0; i < voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z; ++i)
    voxel_grid_TSDF[i] = 1.0f;
  memset(voxel_grid_weight, 0, sizeof(float) * voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z);
  memset(voxel_grid_color, 0, sizeof(float) * voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z);

  // 4. 分配 GPU 内存并上传初始化后的网格数据
  float * gpu_voxel_grid_TSDF;
  float * gpu_voxel_grid_weight;
  float *gpu_voxel_grid_color;   // 新增：颜色体素
  cudaMalloc(&gpu_voxel_grid_TSDF, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float));
  cudaMalloc(&gpu_voxel_grid_weight, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float));
  cudaMalloc(&gpu_voxel_grid_color, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float)); 
  checkCUDA(__LINE__, cudaGetLastError());
  cudaMemcpy(gpu_voxel_grid_TSDF, voxel_grid_TSDF, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_voxel_grid_weight, voxel_grid_weight, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(gpu_voxel_grid_color, voxel_grid_color, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float), cudaMemcpyHostToDevice);
  checkCUDA(__LINE__, cudaGetLastError());
  
  // 分配 GPU 上的辅助变量内存

  // 首先，开辟纹理内存空间
  cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray* cuArray;
  cudaMallocArray(&cuArray, &channelDesc, im_width, im_height);
  // 指定资源描述符
  struct cudaResourceDesc resDesc;
  memset(&resDesc, 0, sizeof(resDesc));
  resDesc.resType = cudaResourceTypeArray;
  resDesc.res.array.array = cuArray;
  // 指定纹理描述符
  struct cudaTextureDesc texDesc;
  memset(&texDesc, 0, sizeof(texDesc));
  texDesc.addressMode[0] = cudaAddressModeBorder;
  texDesc.addressMode[1] = cudaAddressModeBorder;
  texDesc.filterMode = cudaFilterModePoint;      
  texDesc.readMode = cudaReadModeElementType;     
  texDesc.normalizedCoords = 0;// 使用非归一化坐标 (0 ~ width)
  // 创建纹理对象
  cudaTextureObject_t texObj = 0;
  cudaCreateTextureObject(&texObj, &resDesc, &texDesc, NULL);
  

  float * gpu_cam_K;
  float * gpu_cam2base;
  // float * gpu_depth_im;
  float * gpu_color_im;
  cudaMalloc(&gpu_cam_K, 3 * 3 * sizeof(float));
  cudaMemcpy(gpu_cam_K, cam_K, 3 * 3 * sizeof(float), cudaMemcpyHostToDevice); // 上传内参
  cudaMalloc(&gpu_cam2base, 4 * 4 * sizeof(float));
  // cudaMalloc(&gpu_depth_im, im_height * im_width * sizeof(float)); // 用纹理内存代替
  cudaMalloc(&gpu_color_im, im_height * im_width * sizeof(float)); 
  checkCUDA(__LINE__, cudaGetLastError());

  // 5. 循环处理每一帧深度图，进行 TSDF 融合
  for (int frame_idx = first_frame_idx; frame_idx < first_frame_idx + (int)num_frames; ++frame_idx) {

    std::ostringstream curr_frame_prefix;
    curr_frame_prefix << std::setw(6) << std::setfill('0') << frame_idx;

    // 读取当前帧的深度图
    std::string depth_im_file = data_path + "/frame-" + curr_frame_prefix.str() + ".depth.png";
    ReadDepth(depth_im_file, im_height, im_width, depth_im);

    std::string color_im_file = data_path + "/frame-" + curr_frame_prefix.str() + ".color.jpg";
    ReadColor(color_im_file, im_height, im_width, color_im);

    // 读取当前帧的位姿 (Cam -> World)
    std::string cam2world_file = data_path + "/frame-" + curr_frame_prefix.str() + ".pose.txt";
    std::vector<float> cam2world_vec = LoadMatrixFromFile(cam2world_file, 4, 4);
    std::copy(cam2world_vec.begin(), cam2world_vec.end(), cam2world);

    // 计算相对位姿 (Cam -> Base)
    // T_base_cam = T_base_world * T_world_cam
    multiply_matrix(base2world_inv, cam2world, cam2base);

    // 将当前帧数据上传到 GPU
    cudaMemcpy(gpu_cam2base, cam2base, 4 * 4 * sizeof(float), cudaMemcpyHostToDevice);
    // cudaMemcpy(gpu_depth_im, depth_im, im_height * im_width * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy2DToArray(cuArray, 0, 0, depth_im, im_width * sizeof(float), 
                        im_width * sizeof(float), im_height, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_color_im, color_im, im_height * im_width * sizeof(float), cudaMemcpyHostToDevice);
    checkCUDA(__LINE__, cudaGetLastError());

    std::cout << "Fusing: " << depth_im_file << std::endl;

    cudaEventRecord(start);
    // 启动 CUDA Kernel 进行融合
    // Grid 维度: Z * Y
    // Block 维度: 1 (每个 block 只有一个线程，这实际上效率不高，通常 block 会设为 16x16 或 32x32)
    // 每个线程处理一行 X 方向的体素
    Integrate <<< voxel_grid_dim_z, voxel_grid_dim_y >>>(gpu_cam_K, gpu_cam2base, texObj, gpu_color_im,
                                                         im_height, im_width, voxel_grid_dim_x, voxel_grid_dim_y, voxel_grid_dim_z,
                                                         voxel_grid_origin_x, voxel_grid_origin_y, voxel_grid_origin_z, voxel_size, trunc_margin,
                                                         gpu_voxel_grid_TSDF, gpu_voxel_grid_weight, gpu_voxel_grid_color);
    cudaEventRecord(stop);  // <--- 结束计时
    cudaEventSynchronize(stop); // <--- 强制等待 GPU 跑完
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    total_kernel_time += milliseconds; // 累加总时间

  }


  // 6. 将融合结果从 GPU 下载回 CPU
  cudaMemcpy(voxel_grid_TSDF, gpu_voxel_grid_TSDF, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(voxel_grid_weight, gpu_voxel_grid_weight, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(voxel_grid_color, gpu_voxel_grid_color, voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z * sizeof(float), cudaMemcpyDeviceToHost);
  checkCUDA(__LINE__, cudaGetLastError());

  // 7. 保存结果为点云文件 (.ply)
  // 这一步会根据 TSDF 的零水平集 (Zero Level Set) 提取表面点
  std::cout << "Saving surface point cloud (tsdf.ply)..." << std::endl;
  SaveVoxelGrid2SurfacePointCloud("tsdf.ply", voxel_grid_dim_x, voxel_grid_dim_y, voxel_grid_dim_z, 
                                  voxel_size, voxel_grid_origin_x, voxel_grid_origin_y, voxel_grid_origin_z,
                                  voxel_grid_TSDF, voxel_grid_weight, voxel_grid_color, 0.2f, 0.0f);

  // 8. 保存原始 TSDF 网格数据到二进制文件 (.bin)
  // 方便后续使用 MATLAB 或其他工具分析
  std::cout << "Saving TSDF voxel grid values to disk (tsdf.bin)..." << std::endl;
  std::string voxel_grid_saveto_path = "tsdf.bin";
  std::ofstream outFile(voxel_grid_saveto_path, std::ios::binary | std::ios::out);
  float voxel_grid_dim_xf = (float) voxel_grid_dim_x;
  float voxel_grid_dim_yf = (float) voxel_grid_dim_y;
  float voxel_grid_dim_zf = (float) voxel_grid_dim_z;
  outFile.write((char*)&voxel_grid_dim_xf, sizeof(float));
  outFile.write((char*)&voxel_grid_dim_yf, sizeof(float));
  outFile.write((char*)&voxel_grid_dim_zf, sizeof(float));
  outFile.write((char*)&voxel_grid_origin_x, sizeof(float));
  outFile.write((char*)&voxel_grid_origin_y, sizeof(float));
  outFile.write((char*)&voxel_grid_origin_z, sizeof(float));
  outFile.write((char*)&voxel_size, sizeof(float));
  outFile.write((char*)&trunc_margin, sizeof(float));
  for (int i = 0; i < voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z; ++i)
    outFile.write((char*)&voxel_grid_TSDF[i], sizeof(float));
  outFile.close();

  cudaDestroyTextureObject(texObj);
  cudaFreeArray(cuArray);

  std::cout << "========================================" << std::endl;
  std::cout << "Total Kernel Time: " << total_kernel_time << " ms" << std::endl;
  std::cout << "Average Time per Frame: " << total_kernel_time / num_frames << " ms" << std::endl;
  std::cout << "========================================" << std::endl;

  return 0;
}
