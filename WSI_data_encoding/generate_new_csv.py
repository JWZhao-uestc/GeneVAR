
import pandas as pd
import os
from pathlib import Path

def find_wsi_path(search_key, folder_path):
    """
    在指定文件夹中递归查找包含搜索关键字的WSI文件
    优先匹配完全一致的文件名，支持常见WSI格式扩展名
    """
    # 常见全切片图像(WSI)文件扩展名
    wsi_extensions = ['.svs', '.tif', '.tiff', '.ndpi', '.scn', '.mrxs', '.bif']
    
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = Path(root) / file
            stem = file_path.stem  # 获取不带扩展名的文件名
            
            # 先尝试完全匹配
            if stem == search_key and file_path.suffix.lower() in wsi_extensions:
                return str(file_path)
            
            # 次选部分包含（根据实际需求调整）
            if search_key in stem and file_path.suffix.lower() in wsi_extensions:
                return str(file_path)
    
    return None  # 未找到返回None

def add_wsi_column_for_svs(csv_path, folder_path, output_path): # origin svs
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 在第一列后插入新列
    df.insert(1, 'wsi_file_path', None)
    
    # 预先生成文件索引（加速查找）
    file_index = {}
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            path = Path(root) / file
            file_index[path.stem] = str(path)
    
    for root, dirs, files in os.walk('/media/lenovo/DATA2/project/Tumor/tcga/luad_data/'):
        for file in files:
            path = Path(root) / file
            file_index[path.stem] = str(path)
    
    # 遍历处理每一行
    for index, row in df.iterrows():
        search_key = str(row[0])  # 假设第一列是索引0
        
        # 从预生成的索引中查找
        matched_path = file_index.get(search_key)
        
        # 如果没有精确匹配，尝试模糊查找
        if not matched_path:
            for stem, path in file_index.items():
                if search_key in stem:
                    matched_path = path
                    break
        
        df.at[index, 'wsi_file_path'] = matched_path or 'Not Found'
    
    # 保存结果
    df.to_csv(output_path, index=False)
    print(f"处理完成，结果已保存至：{output_path}")

def add_wsi_column_for_h5(csv_path, folder_path, output_path): # origin svs
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 在第一列后插入新列
    df.insert(2, 'h5_patch_wsi_file_path', None)
    
    # 预先生成文件索引（加速查找）
    file_index = {}
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            path = Path(root) / file
            file_index[path.stem] = str(path)
    
    # 遍历处理每一行
    for index, row in df.iterrows():
        search_key = str(row[0])  # 假设第一列是索引0
        
        # 从预生成的索引中查找
        matched_path = file_index.get(search_key)
        
        # 如果没有精确匹配，尝试模糊查找
        if not matched_path:
            for stem, path in file_index.items():
                if search_key in stem:
                    matched_path = path
                    break
        
        df.at[index, 'h5_patch_wsi_file_path'] = matched_path or 'Not Found'
    
    # 保存结果
    df.to_csv(output_path, index=False)
    print(f"处理完成，结果已保存至：{output_path}")

# 使用示例
if __name__ == "__main__":
    csv_path = "tcga_five_encoding.csv"     # 输入CSV路径
    folder_path_1 = "/media/lenovo/ZJW2/WSI_Raw_slide/"     # WSI文件目录
    folder_path_2 = "/media/lenovo/ZJW/Research_code/WSI-C/WSI-finetuning-main/patches/FIVE_patch256_ostu/patches" #"/media/lenovo/ZJW2/WSI_Raw_slide/"     # WSI文件目录
    output_path_1 = "output_add_1.csv"      # 输出路径
    output_path_2 = 'output_add_2.csv'
    add_wsi_column_for_svs(csv_path, folder_path_1, output_path_1)
    add_wsi_column_for_h5(output_path_1, folder_path_2, output_path_2)
    