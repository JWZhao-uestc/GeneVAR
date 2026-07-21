import torch
import cv2
import os
from torchvision import transforms
# os.environ["CUDA_VISIBLE_DEVICES"]='1,3'
import h5py 
from torch.utils.data import Dataset
from tqdm import tqdm
import numpy as np
import openslide
import random
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import DataLoader
import dist
import sys
sys.path.append('../../')
from utils import arg_util
import albumentations as A
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler
from filter import *

def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add_(-1)


def get_sharpen_transform(image):
    transform = A.Compose([
        A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0)
    ])
    augmented = transform(image=image)
    return augmented['image']

def get_contrast_transform(image):
    transform = A.Compose([
        A.CLAHE(clip_limit=(2, 4), tile_grid_size=(8, 8), p=1.0)
    ])
    augmented = transform(image=image)
    return augmented['image']

# def get_local_CLAHE_transform(image):
#     transform = A.Compose([
#         A.CLAHE(clip_limit=(2, 4), tile_grid_size=(4, 4), p=1.0)
#     ])
#     augmented = transform(image=image)
#     return augmented['image']

def random_color_distortion_with_noise_large(image):
    transform = A.Compose([
        # A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=(0.3, 0.7), p=1.0), 
        A.HueSaturationValue(hue_shift_limit=(-30, 30), sat_shift_limit=(-50, 50), val_shift_limit=0, p=1.0),
        A.RGBShift(r_shift_limit=(-50, 50), g_shift_limit=(-70, 70), b_shift_limit=(-70, 70), p=1.0),
        # A.ChannelShuffle(p=0.5),
        # A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        A.GaussNoise(var_limit=(20, 60), p=0.5)
    ])
    augmented = transform(image=image)
    return augmented['image']

class Whole_Slide_Bag_FP(Dataset):
    def __init__(self,
        csv_file,
        max_patches_total,
        pretrained=False,
        custom_transforms=None,
        custom_downsample=1,
        target_patch_size=-1,
        quick=False,
        # save_root_path=None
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
        self.root_path = '/media/lenovo/ZJW2/WSI_Raw_patch_aggregate/'
        self.transforms = custom_transforms
        self.start_index = 0
        # self.length = 0
        self.csv_file = csv_file
        self.max_patches_total = max_patches_total
        self.target_patch_size = target_patch_size
        self.custom_downsample = custom_downsample
        self.images = []
        self.images_color = []
        self.images_reso = []
        self.images_sharp = []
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
        npy_paths = []
        rna_datas = []
        labels = []
        slide_file_names = []
        for i, row in tqdm(csv_file.iterrows()):
            rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
            rna_data = torch.tensor(rna_data, dtype=torch.float32)
            label = row['Labels']
            slide_file_name = row['wsi_file_name']
            npy_path = os.path.join(self.root_path, slide_file_name, 'all.npy')
            npy_paths.append(npy_path)
            rna_datas.append(rna_data)
            labels.append(label)
            slide_file_names.append(slide_file_name)
            
        def process_patch(npy_path, label, rna_data, slide_file_name):
            
            try:
                all_imgs = np.load(npy_path)
                n_patches = all_imgs.shape[0]
                
                # random selected idx
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                # random.seed(42)     # only for gen tokens ##################
                n_patches_index = random.sample(n_patches, n_selected)
                
                # random selected patches
                selected_patches = all_imgs[n_patches_index]

                del all_imgs
                
                # add inventation 
                # sharpen
                selected_patches_sharp_inven = []
                for i in range(selected_patches.shape[0]):
                    selected_patches_sharp_inven.append(get_sharpen_transform(selected_patches[i]))
                # contrast
                selected_patches_con_inven = []
                for i in range(selected_patches.shape[0]):
                    selected_patches_con_inven.append(get_contrast_transform(selected_patches[i]))
                # color anormaly
                selected_patches_color_inven = []
                for i in range(selected_patches.shape[0]):
                    selected_patches_color_inven.append(random_color_distortion_with_noise_large(selected_patches[i]))
                # region
                # for i in range(selected_patches.shape[0]):
                #     all_ = np.concatenate((selected_patches[i], selected_patches_color_inven[i],selected_patches_re_inven[i], selected_patches_color[i]), axis=1)
                #     cv2.imwrite(str(i)+'.png', all_)
                #     if i >= 10:
                #         break
                #exit()
                # endregion
                return (
                        [patch for patch in selected_patches],
                        [patch_color_anom for patch_color_anom in selected_patches_color_inven], 
                        [patch_con_degra for patch_con_degra in selected_patches_con_inven],
                        [patch_sharp for patch_sharp in selected_patches_sharp_inven],
                        [rna_data] * n_selected,
                        [label] * n_selected,
                        [slide_file_name] * n_selected
                        ) 
            except:
                print('error path', npy_path)
                return [], [], [], [], [], [], []

        # 使用线程池并行处理
        from itertools import chain

        results = []
        with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 4)) as executor:
            futures = executor.map(process_patch, npy_paths, labels, rna_datas, slide_file_names)
            for patches_list, patches_coloe_anom_list, patches_con_list, patches_sharp_list, rnas_list, labels_list, names_list in tqdm(futures, total=len(npy_paths)):
                self.images.extend(patches_list)
                self.images_color.extend(patches_coloe_anom_list)
                self.images_reso.extend(patches_con_list)
                self.images_sharp.extend(patches_sharp_list)
                self.rna_data_arrays.extend(rnas_list)
                self.labels.extend(labels_list)
                self.filenames.extend(names_list)
           
    def filter_image_cast_to_tensor(self, image):
        # filtering steps
        grad = getGradientMagnitude(image)
        unique, counts = np.unique(grad, return_counts=True)

        amt = 15
        perc = 50

        if (counts[np.argwhere(unique<=amt)].sum() < 256*256*perc) and not filter_pen_marked(image):
            return torch.from_numpy(image).permute(2,0,1)
        else:
            return None     

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        if self.start_index != 0:
            idx = (self.start_index+idx)%len(self.images)
        
       
        image = self.images[idx] #[256,256,3]

        image = self.filter_image_cast_to_tensor(image)
        rna_data = self.rna_data_arrays[idx]
        # print('rna_data', rna_data.shape)
        wsi_name = self.filenames[idx]
        labels = self.labels[idx]
        
        labels_all = np.array(self.labels)
        
        un_labels_idxs = np.where(labels_all != labels)[0]
        
        image_co_anom_tensor = None
        image_con_tensor = None
        image_sharp_tensor = None
        while image_co_anom_tensor is None:
           idx_1 = np.random.choice(un_labels_idxs, size=1, replace=False)[0]
           image_co_anom = self.images_color[idx_1]
           image_co_anom_tensor = self.filter_image_cast_to_tensor(image_co_anom)
           
        while image_con_tensor is None:
           idx_2 = np.random.choice(un_labels_idxs, size=1, replace=False)[0]
           image_con = self.images_reso[idx_2]
           image_con_tensor = self.filter_image_cast_to_tensor(image_con)
  
        while image_sharp_tensor is None:
           idx_3 = np.random.choice(un_labels_idxs, size=1, replace=False)[0]
           image_sharp = self.images_sharp[idx_3]
           image_sharp_tensor = self.filter_image_cast_to_tensor(image_sharp)

        if image == None:
            out = {
                'image': image,
                'image_co_anom': image,
                'image_con': image,
                'image_sharp': image,
                'rna_data': rna_data,
                'labels': self.labels[idx],
                'wsi_name': wsi_name
            }
        else:
            out = {
                'image': self.transforms(image),
                'image_co_anom': self.transforms(image_co_anom_tensor),
                'image_con': self.transforms(image_con_tensor),
                'image_sharp': self.transforms(image_sharp_tensor),
                'rna_data': rna_data,
                'labels': self.labels[idx],
                'wsi_name': wsi_name
            }
        return out
    
                    

if __name__ == '__main__':
    from torchvision import transforms
    import pandas as pd
    import functools 
    from utils_f import custom_collate_fn
    transform_train = transforms.Compose([
    
        transforms.ConvertImageDtype(torch.float), # zjw added
        # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        normalize_01_into_pm1
    ])
    
    args: arg_util.Args = arg_util.init_dist_and_get_args()
    
    path_csv = '../../WSI_data_encoding/output_add_2.csv'  #config['path_csv']
    train_df = pd.read_csv(path_csv)
    
    # save_root_path = '/media/lenovo/ZJW2/WSI_Raw_patch/'
    
    max_patch_per_wsi = 20
    # from read_data_using_moe import Whole_Slide_Bag_FP
    dataset_train = Whole_Slide_Bag_FP(
                                csv_file=train_df,
                                max_patches_total=max_patch_per_wsi,
                                pretrained=False,
                                custom_transforms=transform_train,
                                custom_downsample=1,
                                target_patch_size=-1,
                                quick=True, ##########
                                #save_root_path=save_root_path
                            )
    

    start_ep = 0
    start_it = 0
    ld_train = DataLoader(
        dataset=dataset_train, num_workers=4, pin_memory=True,
        generator=args.get_different_generator_for_each_rank(), # worker_init_fn=worker_init_fn,
        collate_fn = functools.partial(custom_collate_fn, dataset=dataset_train), # zjw added
        batch_sampler=DistInfiniteBatchSampler(
            dataset_len=len(dataset_train), glb_batch_size=12, same_seed_for_all_ranks=0,
            shuffle=True, fill_last=True, rank=dist.get_rank(), world_size=dist.get_world_size(), start_ep=start_ep, start_it=start_it,
        ),
    )
    
    
    print(len(ld_train))
    print(f'[dataloader multi processing] ...', end='', flush=True)
    
    for iter_data in ld_train:
        print(iter_data['image'].shape)
        print(iter_data['image_co_anom'].shape)
        print(iter_data['image_con'].shape)
        print(iter_data['image_sharp'].shape)
        a = iter_data['image'][0].permute(1,2,0)
        b = iter_data['image_co_anom'][0].permute(1,2,0)
        c = iter_data['image_con'][0].permute(1,2,0)
        d = iter_data['image_sharp'][0].permute(1,2,0)
        a = np.array(a) * 127.5 + 127.5
        b = np.array(b) * 127.5 + 127.5
        c = np.array(c) * 127.5 + 127.5
        cv2.imwrite('111.png', a)
        cv2.imwrite('222.png', b)
        cv2.imwrite('333.png', c)
        
        exit()
        
        # 'image': image,
        #         'image_co_anom': image,
        #         'image_re_degrad': image,
        #         'rna_data': rna_data,
        #         'labels': self.labels[idx],
        #         'wsi_name': wsi_name