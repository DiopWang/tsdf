// ---------------------------------------------------------
// 作者: Andy Zeng, 普林斯顿大学, 2016
// ---------------------------------------------------------

#include <vector>
#include <opencv2/opencv.hpp>

// 将 TSDF 体素网格转换为表面点云并保存为 .ply 文件
// 参数说明：
// - file_name: 输出文件名 (例如 "tsdf.ply")
// - voxel_grid_dim_x/y/z: 网格各维度体素数量
// - voxel_size: 每个体素的物理尺寸（米）
// - voxel_grid_origin_x/y/z: 网格原点在 Base Frame 的坐标
// - voxel_grid_TSDF: TSDF 值的数组指针
// - voxel_grid_weight: 权重值的数组指针
// - tsdf_thresh: 提取表面的阈值（绝对值小于此值的体素被视为表面点）
// - weight_thresh: 权重阈值（权重需大于此值才被视为有效）
void SaveVoxelGrid2SurfacePointCloud(
  const std::string &file_name, 
  int voxel_grid_dim_x, 
  int voxel_grid_dim_y, 
  int voxel_grid_dim_z,
  float voxel_size, 
  float voxel_grid_origin_x, 
  float voxel_grid_origin_y, 
  float voxel_grid_origin_z, 
  float * voxel_grid_TSDF, 
  float * voxel_grid_weight,
  float *voxel_grid_color, // 新增：颜色体素
  float tsdf_thresh, 
  float weight_thresh
  ) {

  // 1. 统计满足条件的点总数，用于写入 ply 文件头
  int num_pts = 0;
  for (int i = 0; i < voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z; i++)
    if (std::abs(voxel_grid_TSDF[i]) < tsdf_thresh && voxel_grid_weight[i] > weight_thresh)
      num_pts++;

  // 2. 创建并写入 .ply 文件头信息
  FILE *fp = fopen(file_name.c_str(), "w");
  fprintf(fp, "ply\n");
  fprintf(fp, "format binary_little_endian 1.0\n"); // 使用小端二进制格式
  fprintf(fp, "element vertex %d\n", num_pts);      // 顶点总数
  fprintf(fp, "property float x\n");
  fprintf(fp, "property float y\n");
  fprintf(fp, "property float z\n");
  if (voxel_grid_color != nullptr) {
    fprintf(fp, "property uchar red\n");
    fprintf(fp, "property uchar green\n");
    fprintf(fp, "property uchar blue\n");
  }
  fprintf(fp, "end_header\n");

  // 3. 写入点云数据
  for (int i = 0; i < voxel_grid_dim_x * voxel_grid_dim_y * voxel_grid_dim_z; i++) {

    // 筛选条件：TSDF 值接近 0 (表面) 且 权重足够大 (观测置信度高)
    if (std::abs(voxel_grid_TSDF[i]) < tsdf_thresh && voxel_grid_weight[i] > weight_thresh) {

      // 将一维索引 i 反解为三维网格索引 (z, y, x)
      // 注意内存布局顺序通常是: z -> y -> x (z 变化最慢)
      int z = floor(i / (voxel_grid_dim_x * voxel_grid_dim_y));
      int y = floor((i - (z * voxel_grid_dim_x * voxel_grid_dim_y)) / voxel_grid_dim_x);
      int x = i - (z * voxel_grid_dim_x * voxel_grid_dim_y) - (y * voxel_grid_dim_x);

      // 将网格索引转换为物理坐标 (Base Frame)
      float pt_base_x = voxel_grid_origin_x + (float) x * voxel_size;
      float pt_base_y = voxel_grid_origin_y + (float) y * voxel_size;
      float pt_base_z = voxel_grid_origin_z + (float) z * voxel_size;
      
      // 写入 xyz 坐标
      fwrite(&pt_base_x, sizeof(float), 1, fp);
      fwrite(&pt_base_y, sizeof(float), 1, fp);
      fwrite(&pt_base_z, sizeof(float), 1, fp);

      if (voxel_grid_color != nullptr) {
        // 解码颜色: color = b*256*256 + g*256 + r
        float color_val = voxel_grid_color[i];
        int color_int = static_cast<int>(std::round(color_val));
        unsigned char b = static_cast<unsigned char>(color_int / (256 * 256));
        unsigned char g = static_cast<unsigned char>((color_int - b * 256 * 256) / 256);
        unsigned char r = static_cast<unsigned char>(
            color_int - b * 256 * 256 - g * 256);

        // PLY 里通常是 RGB 顺序
        fwrite(&r, sizeof(unsigned char), 1, fp);
        fwrite(&g, sizeof(unsigned char), 1, fp);
        fwrite(&b, sizeof(unsigned char), 1, fp);
      }
    }
  }
  fclose(fp);
}

// 从文本文件加载 M x N 的矩阵 (数字间以空格或制表符分隔)
// 返回一个包含矩阵数据的 float vector (行优先顺序)
std::vector<float> LoadMatrixFromFile(std::string filename, int M, int N) {
  std::vector<float> matrix;
  FILE *fp = fopen(filename.c_str(), "r");
  for (int i = 0; i < M * N; i++) {
    float tmp;
    int iret = fscanf(fp, "%f", &tmp); // 读取浮点数
    matrix.push_back(tmp);
  }
  fclose(fp);
  return matrix;
}

// 读取深度图像 (尺寸 H x W)，并将深度值（转换为米）保存到 float 数组中
// 假设深度图格式为 16-bit PNG，原始单位为毫米 (mm)
void ReadDepth(std::string filename, int H, int W, float * depth) {
  // 使用 OpenCV 读取图像，IMREAD_UNCHANGED 保持原始深度信息 (16位)
  cv::Mat depth_mat = cv::imread(filename, cv::IMREAD_UNCHANGED);
  if (depth_mat.empty()) {
    std::cout << "Error: depth image file not read!" << std::endl;
    cv::waitKey(0);
  }
  // 遍历图像像素
  for (int r = 0; r < H; ++r)
    for (int c = 0; c < W; ++c) {
      // 毫米转米: / 1000.0
      // depth_mat.at<unsigned short>(r, c) 获取 16位无符号整数深度值
      depth[r * W + c] = (float)(depth_mat.at<unsigned short>(r, c)) / 1000.0f;
      
      // 简单的数据清洗：如果深度大于 6米，认为是无效或背景，置为 0
      if (depth[r * W + c] > 6.0f) 
        depth[r * W + c] = 0;
    }
}

void ReadColor(const std::string &filename, int H, int W, float *color)
{
    cv::Mat color_mat = cv::imread(filename, cv::IMREAD_COLOR);
    if (color_mat.empty()) {
        std::cout << "Error: color image file not read! " << filename << std::endl;
        cv::waitKey(0);
    }

    if (color_mat.rows != H || color_mat.cols != W) {
        std::cout << "Warning: color image size mismatch, resizing." << std::endl;
        cv::resize(color_mat, color_mat, cv::Size(W, H));
    }

    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            cv::Vec3b bgr = color_mat.at<cv::Vec3b>(r, c);
            unsigned char b = bgr[0];
            unsigned char g = bgr[1];
            unsigned char rr = bgr[2];
            int packed = b * 256 * 256 + g * 256 + rr;
            color[r * W + c] = static_cast<float>(packed);
        }
    }
}

// 4x4 矩阵乘法 (矩阵以行优先的一维 float 数组存储)
// mOut = m1 * m2
void multiply_matrix(const float m1[16], const float m2[16], float mOut[16]) {
  // 手动展开计算矩阵每一项
  mOut[0]  = m1[0] * m2[0]  + m1[1] * m2[4]  + m1[2] * m2[8]   + m1[3] * m2[12];
  mOut[1]  = m1[0] * m2[1]  + m1[1] * m2[5]  + m1[2] * m2[9]   + m1[3] * m2[13];
  mOut[2]  = m1[0] * m2[2]  + m1[1] * m2[6]  + m1[2] * m2[10]  + m1[3] * m2[14];
  mOut[3]  = m1[0] * m2[3]  + m1[1] * m2[7]  + m1[2] * m2[11]  + m1[3] * m2[15];

  mOut[4]  = m1[4] * m2[0]  + m1[5] * m2[4]  + m1[6] * m2[8]   + m1[7] * m2[12];
  mOut[5]  = m1[4] * m2[1]  + m1[5] * m2[5]  + m1[6] * m2[9]   + m1[7] * m2[13];
  mOut[6]  = m1[4] * m2[2]  + m1[5] * m2[6]  + m1[6] * m2[10]  + m1[7] * m2[14];
  mOut[7]  = m1[4] * m2[3]  + m1[5] * m2[7]  + m1[6] * m2[11]  + m1[7] * m2[15];

  mOut[8]  = m1[8] * m2[0]  + m1[9] * m2[4]  + m1[10] * m2[8]  + m1[11] * m2[12];
  mOut[9]  = m1[8] * m2[1]  + m1[9] * m2[5]  + m1[10] * m2[9]  + m1[11] * m2[13];
  mOut[10] = m1[8] * m2[2]  + m1[9] * m2[6]  + m1[10] * m2[10] + m1[11] * m2[14];
  mOut[11] = m1[8] * m2[3]  + m1[9] * m2[7]  + m1[10] * m2[11] + m1[11] * m2[15];

  mOut[12] = m1[12] * m2[0] + m1[13] * m2[4] + m1[14] * m2[8]  + m1[15] * m2[12];
  mOut[13] = m1[12] * m2[1] + m1[13] * m2[5] + m1[14] * m2[9]  + m1[15] * m2[13];
  mOut[14] = m1[12] * m2[2] + m1[13] * m2[6] + m1[14] * m2[10] + m1[15] * m2[14];
  mOut[15] = m1[12] * m2[3] + m1[13] * m2[7] + m1[14] * m2[11] + m1[15] * m2[15];
}

// 4x4 矩阵求逆 (矩阵以行优先的一维 float 数组存储)
// 使用伴随矩阵法或高斯消元法的硬编码实现
bool invert_matrix(const float m[16], float invOut[16]) {
  float inv[16], det;
  int i;
  // 计算伴随矩阵的各个元素...
  // (由于代码较长且为纯数学公式实现，此处省略具体公式注释，核心逻辑是计算代数余子式)
  inv[0] = m[5]  * m[10] * m[15] -
           m[5]  * m[11] * m[14] -
           m[9]  * m[6]  * m[15] +
           m[9]  * m[7]  * m[14] +
           m[13] * m[6]  * m[11] -
           m[13] * m[7]  * m[10];
  // ... (省略中间部分冗长的代数余子式计算) ...
  inv[4] = -m[4]  * m[10] * m[15] +
           m[4]  * m[11] * m[14] +
           m[8]  * m[6]  * m[15] -
           m[8]  * m[7]  * m[14] -
           m[12] * m[6]  * m[11] +
           m[12] * m[7]  * m[10];
  // ...

  inv[8] = m[4]  * m[9] * m[15] -
           m[4]  * m[11] * m[13] -
           m[8]  * m[5] * m[15] +
           m[8]  * m[7] * m[13] +
           m[12] * m[5] * m[11] -
           m[12] * m[7] * m[9];

  inv[12] = -m[4]  * m[9] * m[14] +
            m[4]  * m[10] * m[13] +
            m[8]  * m[5] * m[14] -
            m[8]  * m[6] * m[13] -
            m[12] * m[5] * m[10] +
            m[12] * m[6] * m[9];

  inv[1] = -m[1]  * m[10] * m[15] +
           m[1]  * m[11] * m[14] +
           m[9]  * m[2] * m[15] -
           m[9]  * m[3] * m[14] -
           m[13] * m[2] * m[11] +
           m[13] * m[3] * m[10];

  inv[5] = m[0]  * m[10] * m[15] -
           m[0]  * m[11] * m[14] -
           m[8]  * m[2] * m[15] +
           m[8]  * m[3] * m[14] +
           m[12] * m[2] * m[11] -
           m[12] * m[3] * m[10];

  inv[9] = -m[0]  * m[9] * m[15] +
           m[0]  * m[11] * m[13] +
           m[8]  * m[1] * m[15] -
           m[8]  * m[3] * m[13] -
           m[12] * m[1] * m[11] +
           m[12] * m[3] * m[9];

  inv[13] = m[0]  * m[9] * m[14] -
            m[0]  * m[10] * m[13] -
            m[8]  * m[1] * m[14] +
            m[8]  * m[2] * m[13] +
            m[12] * m[1] * m[10] -
            m[12] * m[2] * m[9];

  inv[2] = m[1]  * m[6] * m[15] -
           m[1]  * m[7] * m[14] -
           m[5]  * m[2] * m[15] +
           m[5]  * m[3] * m[14] +
           m[13] * m[2] * m[7] -
           m[13] * m[3] * m[6];

  inv[6] = -m[0]  * m[6] * m[15] +
           m[0]  * m[7] * m[14] +
           m[4]  * m[2] * m[15] -
           m[4]  * m[3] * m[14] -
           m[12] * m[2] * m[7] +
           m[12] * m[3] * m[6];

  inv[10] = m[0]  * m[5] * m[15] -
            m[0]  * m[7] * m[13] -
            m[4]  * m[1] * m[15] +
            m[4]  * m[3] * m[13] +
            m[12] * m[1] * m[7] -
            m[12] * m[3] * m[5];

  inv[14] = -m[0]  * m[5] * m[14] +
            m[0]  * m[6] * m[13] +
            m[4]  * m[1] * m[14] -
            m[4]  * m[2] * m[13] -
            m[12] * m[1] * m[6] +
            m[12] * m[2] * m[5];

  inv[3] = -m[1] * m[6] * m[11] +
           m[1] * m[7] * m[10] +
           m[5] * m[2] * m[11] -
           m[5] * m[3] * m[10] -
           m[9] * m[2] * m[7] +
           m[9] * m[3] * m[6];

  inv[7] = m[0] * m[6] * m[11] -
           m[0] * m[7] * m[10] -
           m[4] * m[2] * m[11] +
           m[4] * m[3] * m[10] +
           m[8] * m[2] * m[7] -
           m[8] * m[3] * m[6];

  inv[11] = -m[0] * m[5] * m[11] +
            m[0] * m[7] * m[9] +
            m[4] * m[1] * m[11] -
            m[4] * m[3] * m[9] -
            m[8] * m[1] * m[7] +
            m[8] * m[3] * m[5];

  inv[15] = m[0] * m[5] * m[10] -
            m[0] * m[6] * m[9] -
            m[4] * m[1] * m[10] +
            m[4] * m[2] * m[9] +
            m[8] * m[1] * m[6] -
            m[8] * m[2] * m[5];

  // 计算行列式 det
  det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];

  if (det == 0)
    return false; // 不可逆

  det = 1.0 / det;

  // 将伴随矩阵除以行列式，得到逆矩阵
  for (i = 0; i < 16; i++)
    invOut[i] = inv[i] * det;

  return true;
}

// 打印致命错误信息并终止程序
void FatalError(const int lineNumber = 0) {
  std::cerr << "FatalError";
  if (lineNumber != 0) std::cerr << " at LINE " << lineNumber;
  std::cerr << ". Program Terminated." << std::endl;
  cudaDeviceReset(); // 重置 CUDA 设备
  exit(EXIT_FAILURE);
}

// 检查 CUDA 调用状态，如果有错误则报错并退出
void checkCUDA(const int lineNumber, cudaError_t status) {
  if (status != cudaSuccess) {
    std::cerr << "CUDA failure at LINE " << lineNumber << ": " << status << std::endl;
    FatalError();
  }
}
