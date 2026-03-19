# -*- coding: utf-8 -*-
"""
优化版本：自适应点阵识别与提取程序 (工业级封装版)
特色：
1. 内存无损直读（拒绝极慢的硬盘 I/O）
2. 智能轮廓分块（自适应段落分割，抛弃固定像素距离）
3. 动态行列阈值（自适应缩放比例）
4. 全自动批量流水线（自动创建目录、处理、合并、清理）
"""

import cv2
import os
import PIL.Image as Image
import numpy as np
from scipy.stats import linregress
from tqdm import tqdm

# =============================================================================
def tiff2gray_smart(imgin):
    """
    直接在内存中将 TIFF 转换为 OpenCV 的灰度矩阵，极速且无损
    """
    Image.MAX_IMAGE_PIXELS = None
    pil_img = Image.open(imgin)
    pil_gray = pil_img.convert('L')
    opencv_gray = np.array(pil_gray)
    return opencv_gray

# =============================================================================
def gray2binary(img):
    """
    将灰度图像转换为二值图像
    """
    # 使用自适应阈值进行二值化，参数189和-40为经验值
    binary_img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 189, -40)
    return binary_img

# =============================================================================
def img_resize(image):
    """
    调整图像大小，保持宽高比
    """
    height, width = image.shape[0], image.shape[1]
    width_new = height // 2
    height_new = width // 2
    if width / height >= width_new / height_new:
        img_new = cv2.resize(image, (width_new, int(height * width_new / width)))
    else:
        img_new = cv2.resize(image, (int(width * height_new / height), height_new))
    return img_new

# =============================================================================
def img2dots(image):
    """
    处理二值图像，按自然段落（大轮廓）提取点坐标
    输出：一个二维列表，例如 [[块1的点], [块2的点], ...]
    """
    # 1. 形态学闭运算连接相邻点，形成包裹一整段的“大外框”
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (150, 100))
    closed_image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    
    # 2. 查找外部大轮廓
    contours, _ = cv2.findContours(closed_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    large_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 1000]
    
    if not large_contours:
        return []

    # 3. 将大轮廓按 Y 坐标从上到下排序，保证文本顺序正确
    bounding_boxes = [cv2.boundingRect(c) for c in large_contours]
    large_contours = [c for _, c in sorted(zip(bounding_boxes, large_contours), key=lambda b: b[0][1])]
    
    all_blocks_coordinates = []
    
    # 4. 逐个处理每个文本块
    for contour in large_contours:
        x, y, w, h = cv2.boundingRect(contour)
        sub_image = image[y:y+h, x:x+w]
        sub_contours, _ = cv2.findContours(sub_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        block_coords = []  # 存放当前段落内部的所有点
        for sub_cnt in sub_contours:
            area = cv2.contourArea(sub_cnt)
            perimeter = cv2.arcLength(sub_cnt, True)
            if perimeter == 0:
                continue
            circularity = (4 * np.pi * area) / (perimeter ** 2)
            
            # 筛选符合点阵特征的点
            if 0.8 < area < 100 and 0.2 < circularity < 1.2:
                M = cv2.moments(sub_cnt)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"]) + x
                    cy = int(M["m01"] / M["m00"]) + y
                    block_coords.append((cx, cy))
                    
        if len(block_coords) > 5:  # 过滤掉太小的噪点块
            all_blocks_coordinates.append(block_coords)
            
    return all_blocks_coordinates

# =============================================================================
def rotatematrix(angle):
    """生成旋转矩阵"""
    return np.array([
        [np.cos(-angle), -np.sin(-angle)],
        [np.sin(-angle), np.cos(-angle)]
    ])

# =============================================================================
def dotsrotateMRA(coordinates):
    """计算点集的最小外接矩形并旋转点集"""
    points_array = np.float32(np.array(coordinates))
    rect = cv2.minAreaRect(points_array)
    angle = rect[2]
    if angle > 45:
        angle = angle - 90
    angle = np.radians(angle)
    rotation_matrix = rotatematrix(angle)
    rotated_points = points_array @ rotation_matrix.T
    return rotated_points, angle

# =============================================================================
def point2binary(blobs):
    """
    将点集转换为二进制矩阵，动态自适应计算行列间距
    """
    blobs = np.array(blobs)
    
    # 基础旋转
    angle = dotsrotateMRA(blobs)[1]
    rotation_matrix = rotatematrix(angle)
    blobs = blobs @ rotation_matrix.T
    blobs = blobs[np.argsort(blobs[:, 1])]
    
    x = blobs[:, 0]
    y = blobs[:, 1]
    
    # 线性回归微调角度
    x_subset = x[:100] if len(x) >= 100 else x
    y_subset = y[:100] if len(y) >= 100 else y
    if len(x_subset) > 1:
        slope, intercept, r_value, p_value, std_err = linregress(x_subset, y_subset)
        angle = np.arctan(slope)
        if angle:
            rotation_matrix = rotatematrix(angle)
            blobs = blobs @ rotation_matrix.T
            blobs = blobs[np.argsort(blobs[:, 1])]
            
    blob_Y = [pt[1] for pt in blobs]
    blob_X = sorted([pt[0] for pt in blobs])
    
    # ---------------- 动态计算 Y（行）间距阈值 ----------------
    y_diffs = np.diff(blob_Y)
    real_y_gaps = y_diffs[y_diffs > 3]  # 排除同行内的微小坐标抖动
    dynamic_y_thresh = np.median(real_y_gaps) * 0.5 if len(real_y_gaps) > 0 else 5
    
    index_ychange = []
    last_y = blob_Y[0]
    yline = 1
    for i, y_val in enumerate(blob_Y):
        if y_val - last_y > dynamic_y_thresh:  # 自适应换行
            index_ychange.append(i)
            yline += 1
        last_y = y_val

    # ---------------- 动态计算 X（列）间距阈值 ----------------
    x_diffs = np.diff(blob_X)
    real_x_gaps = x_diffs[x_diffs > 3]
    dynamic_x_thresh = np.median(real_x_gaps) * 0.5 if len(real_x_gaps) > 0 else 5
    
    index_xchange = []
    last_x = blob_X[0]
    xline = 1
    for i, x_val in enumerate(blob_X):
        if x_val - last_x > dynamic_x_thresh:  # 自适应换列
            index_xchange.append(i)
            xline += 1
        last_x = x_val

    # 填充二进制矩阵
    A = np.zeros([yline, xline])
    j = 0
    start = 0
    len_blobs = len(blobs)
    index_ychange.append(len_blobs)
    index_xchange.append(len_blobs)
    
    for _end in index_ychange:
        for k in range(start, _end):
            x_val = blobs[k][0]
            x_index = blob_X.index(x_val)
            for i, m in enumerate(index_xchange):
                if x_index < m:
                    break
            A[j, i] = 1
        start = _end
        j += 1
        
    return A

# =============================================================================
def process_image(input_tiff, output_dir):
    """
    单张图片的核心处理逻辑
    """
    suffix = os.path.splitext(os.path.basename(input_tiff))[0]
    output_txt = os.path.join(output_dir, f"output-h1-{suffix}.txt") 
    
    img_jpg_L = tiff2gray_smart(input_tiff) 
    img_jpg = img_resize(img_jpg_L) 
    img_binary = gray2binary(img_jpg) 
    
    # 智能提取分段点集
    blocks_coordinates = img2dots(img_binary) 
    print(f"   - [{suffix}] 成功划分出 {len(blocks_coordinates)} 个段落") 
    
    with open(output_txt, "w", encoding="utf-8") as file:
        pass  # 清空旧文件
        
    # 直接遍历切分好的段落
    for block_coords in tqdm(blocks_coordinates, desc=f"   - 处理段落", leave=False):
        if len(block_coords) < 3:
            continue
            
        result = point2binary(block_coords).astype(int) 
        with open(output_txt, "a", encoding="utf-8") as file:
            for row in result:
                if np.sum(row > 0) > 2:  # 排除空行或极少噪点的行
                    file.write(''.join(map(str, row))) 
            file.write('\n\n') 
            
    return output_txt

# =============================================================================
def concatenate_text_files(input_files, output_file):
    """合并收集到的所有临时文本文件"""
    try:
        with open(output_file, 'w', encoding='utf-8') as outfile:
            for file_path in input_files:
                with open(file_path, 'r', encoding='utf-8') as infile:
                    content = infile.read()
                    outfile.write(content)
                    if content and not content.endswith('\n'):
                        outfile.write('\n')
        return True
    except Exception as e:
        print(f"❌ 合并文件时出错：{e}")
        return False

# =============================================================================
def batch_process_directory(input_folder, output_dir_name):
    """
    【全新调度核心】接管整个文件夹的生命周期
    """
    if not os.path.exists(input_folder):
        print(f"❌ 错误: 找不到图片文件夹 '{input_folder}'")
        return

    output_dir = os.path.join(input_folder, 'output_zero_one')
    os.makedirs(output_dir, exist_ok=True)
    print(f"📁 输出目录已就绪: {output_dir}")

    tiff_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.tiff', '.tif'))]
    tiff_files.sort()

    if not tiff_files:
        print(f"⚠️ 在文件夹 '{input_folder}' 中未发现 TIFF 图片。")
        return
        
    print(f"🔍 共找到 {len(tiff_files)} 张 TIFF 图片，开始批量流水线处理...\n")
    
    temp_txt_files = [] 
    for tiff_name in tiff_files:
        print(f"▶️ 开始处理: {tiff_name}")
        tiff_path = os.path.join(input_folder, tiff_name)
        try:
            output_txt_path = process_image(tiff_path, output_dir)
            temp_txt_files.append(output_txt_path)
        except Exception as e:
            print(f"❌ 处理 {tiff_name} 失败: {e}")

    print("\n🔄 所有图片处理完毕，正在拼接最终结果...")
    final_output_file = os.path.join(output_dir, output_dir_name + '.txt')
    
    if concatenate_text_files(temp_txt_files, final_output_file):
        print(f"✔️ 文件已成功拼接至: {os.path.basename(final_output_file)}")
        print("🧹 启动自动清理程序...")
        
        for temp_file in temp_txt_files:
            if os.path.exists(temp_file): 
                try:
                    os.remove(temp_file)
                    print(f"   - 已清除临时文件: {os.path.basename(temp_file)}")
                except Exception as e:
                    print(f"   - ⚠️ 删除失败 {temp_file}: {e}")
                    
        print("\n🎉 全部自动化流程完美执行完毕！")
    else:
        print("\n⚠️ 拼接环节出现异常，已为您保留临时文件以供排查。")

# =============================================================================
if __name__ == "__main__":
    # 【极简的主入口】
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 指向你的图片文件夹 (默认为代码同目录下的 'image' 文件夹)
    folder_path = os.path.join(base_dir, 'ima2026_01_22')
    output_dir_name = 'combined_output-file-all-5'  # 最终输出文件名（不带扩展名）
    
    # 一键启动流水线
    batch_process_directory(folder_path, output_dir_name)

        # 指向你的图片文件夹 (默认为代码同目录下的 'image' 文件夹)
    folder_path = os.path.join(base_dir, 'ima2026_01_20')
    output_dir_name = 'combined_output-file-all-5'  # 最终输出文件名（不带扩展名）
    
    # 一键启动流水线
    batch_process_directory(folder_path, output_dir_name)

        # 指向你的图片文件夹 (默认为代码同目录下的 'image' 文件夹)
    folder_path = os.path.join(base_dir, 'ima2026_01_07')
    output_dir_name = 'combined_output-file-all-5'  # 最终输出文件名（不带扩展名）
    
    # 一键启动流水线
    batch_process_directory(folder_path, output_dir_name)