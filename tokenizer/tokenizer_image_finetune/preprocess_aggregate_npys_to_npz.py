import os
import numpy as np
from tqdm import tqdm

# 路径
A = '/media/lenovo/ZJW2/WSI_Raw_patch/'   # 原始文件夹
C = '/media/lenovo/ZJW2/WSI_Raw_patch_aggregate/'   # 输出文件夹

# 遍历 A 下的所有子文件夹
for subdir in tqdm(os.listdir(A), desc='Processing folders'):
    subdir_path = os.path.join(A, subdir)
    if not os.path.isdir(subdir_path):
        continue

    # 寻找该子文件夹下所有 .npy 文件
    npy_files = [f for f in os.listdir(subdir_path) if f.endswith('.npy')]
    npy_files.sort()  # 可选，保证顺序一致

    arrays = []
    for npy_file in tqdm(npy_files, desc=f'Reading {subdir}', leave=False):
        npy_path = os.path.join(subdir_path, npy_file)
        arr = np.load(npy_path)

        # 检查 shape 是否正确
        if arr.shape != (256, 256, 3):
            print(f"Skipping {npy_path} due to unexpected shape: {arr.shape}")
            continue
        arrays.append(arr)

    if len(arrays) == 0:
        print(f"No valid npy files in {subdir}")
        continue

    # 拼接为 [N, 256, 256, 3]
    stacked_array = np.stack(arrays, axis=0)

    # 创建 C 下同名子文件夹
    output_subdir = os.path.join(C, subdir)
    os.makedirs(output_subdir, exist_ok=True)

    # 保存为 all.npy（或使用其他名称）
    output_path = os.path.join(output_subdir, 'all.npy')
    np.save(output_path, stacked_array)

    print(f"Saved {output_path}, shape: {stacked_array.shape}")
    # break
