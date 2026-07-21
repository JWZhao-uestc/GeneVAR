import torch
import cv2
import os
import h5py 
from torch.utils.data import Dataset
from tqdm import tqdm
import numpy as np
import openslide
import random
from concurrent.futures import ThreadPoolExecutor

class Whole_Slide_Bag_FP(Dataset):
    def __init__(self,
        csv_file,
        max_patches_total,
        pretrained=False,
        custom_transforms=None,
        custom_downsample=1,
        target_patch_size=-1,
        quick=False,
        save_root_path=None
        ):
        """
        Args:
            file_path (string): Path to the .h5 file containing patched data.
            pretrained (bool): Use ImageNet transforms
            custom_transforms (callable, optional): Optional transform to be applied on a sample
            custom_downsample (int): Custom defined downscale factor (overruled by target_patch_size)
            target_patch_size (int): Custom defined image size before embedding
        """
        # self.pretrained=pretrained
        # if not custom_transforms:
        #     self.roi_transforms = eval_transforms(pretrained=pretrained)
        # else:
        #     self.roi_transforms = custom_transforms
        self.transforms = custom_transforms
        self.start_index = 0
        # self.length = 0
        self.csv_file = csv_file
        self.max_patches_total = max_patches_total
        self.target_patch_size = target_patch_size
        self.custom_downsample = custom_downsample
        self.images = []
        self.rna_data_arrays = []
        self.filenames = []
        self.labels = []
        self.quick = quick
        self._process()
        
    def _process(self):
        if self.quick:
            csv_file = self.csv_file.sample(20, random_state=42)
        else:
            csv_file = self.csv_file
        
        total_patches = 0
        for i, row in tqdm(csv_file.iterrows()):
            rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
            rna_data = torch.tensor(rna_data, dtype=torch.float32)
            label = row['Labels']
            # slide_file_path = row['wsi_file_name']
            # h5_file_path = row['wsi_path_file_name']
            slide_file_path = row['wsi_file_path'] 
            slide_file_name = row['wsi_file_name']
            h5_file_path = row['h5_patch_wsi_file_path'] 
            # print('h5_file_path', h5_file_path)
            # exit()
            # image_sets = []
            if h5_file_path == 'Not Found':
                continue
            if pd.notnull(h5_file_path):
                
                if not os.path.exists(h5_file_path):
                    print(h5_file_path)
                    continue
                
                with h5py.File(h5_file_path, "r") as f:
                    dset = f['coords']
                    patch_level = f['coords'].attrs['patch_level']
                    patch_size = f['coords'].attrs['patch_size']
                    n_patches = len(dset)
                    
                    if self.target_patch_size > 0:
                        target_patch_size = (target_patch_size, ) * 2
                    elif self.custom_downsample > 1:
                        target_patch_size = (patch_size // self.custom_downsample, ) * 2
                    else:
                        target_patch_size = None
                    temp_patch_level, temp_patch_size = patch_level, patch_size  
                    n_selected = min(n_patches, self.max_patches_total)
                    n_patches= list(range(n_patches))
                    # random.seed(42)     # only for gen tokens ##################
                    n_patches_index = random.sample(n_patches, n_selected)
                    # 一次性读取所有坐标
                    coords = dset[sorted(n_patches_index)]
                    
                    # 使用线程池并行读取和处理图像
                    def process_patch(coord):
                        try:
                            wsi = openslide.open_slide(slide_file_path)
                        except:
                            print('error path' , slide_file_path)
                            return None
                        temp_patch_level = patch_level
                        temp_patch_size = patch_size
                        while True:
                            try:
                                img = wsi.read_region(np.asarray(coord), temp_patch_level, (temp_patch_size, temp_patch_size)).convert('RGB')
                                img = np.array(img)
                                return img
                            except Exception as e:
                                # # 降级处理
                                # temp_patch_level += 1
                                # temp_patch_size //= 2
                                # if temp_patch_size < 16:  # 安全阈值
                                #     print(f'无法读取坐标 {coord}: {str(e)}')
                                #     return None
                                temp_patch_level, temp_patch_size = temp_patch_level+1, temp_patch_size//2
                                print('index error:', coord)
                                return None

                    # 使用线程池并行处理
                    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as executor:
                        images_list = list(executor.map(process_patch, coords))

                    # 过滤掉读取失败的图像
                    valid_images = images_list #[img for img in images_list if img is not None]
                    # total_patches+=len(coords)
                    # print(total_patches, len(valid_images))
                    self.images.extend(valid_images)
                    # self.rna_data_arrays.extend([rna_data] * len(valid_images))
                    # self.filenames.extend([os.path.basename(slide_file_path)] * len(valid_images))
                    # self.labels.extend([label] * len(valid_images))
                    save_path = os.path.join(save_root_path, slide_file_name)
                    # print(os.path.exists(save_path))
                    if not os.path.exists(save_path):
                        #print("****")
                        #print(save_path)
                        os.makedirs(save_path)
                    #exit()
                    print(len(self.images))
                    for i in range(len(self.images)):
                        save_npy_path = os.path.join(save_path, str(i)+'.npy')
                        #print(save_npy_path, self.images[i].shape)
                        np.save(save_npy_path, self.images[i])
                        if i % 50 == 0:
                            tmp = np.load(save_npy_path)
                            #print(self.images[i][0][0], tmp[0][0])
                            assert self.images[i][0][0].any() == tmp[0][0].any()
                        #break
                    self.images=[]
                    #exit()
                    

if __name__ == '__main__':
    from torchvision import transforms
    import pandas as pd
    import functools 
    from utils_f import custom_collate_fn
    transform_train = None
    
    path_csv = '../../WSI_data_encoding/output_add_2.csv'  #config['path_csv']
    train_df = pd.read_csv(path_csv)
    
    save_root_path = '/media/lenovo/ZJW2/WSI_Raw_patch/'
    
    max_patch_per_wsi = 500
    #from read_data_using_moe import Whole_Slide_Bag_FP
    dataset_train = Whole_Slide_Bag_FP(
                                csv_file=train_df,
                                max_patches_total=max_patch_per_wsi,
                                pretrained=False,
                                custom_transforms=transform_train,
                                custom_downsample=1,
                                target_patch_size=-1,
                                #quick=True, ##########
                                save_root_path=save_root_path
                            )