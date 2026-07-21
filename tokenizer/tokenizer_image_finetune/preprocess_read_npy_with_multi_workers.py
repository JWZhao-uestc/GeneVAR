import torch
import cv2
import os
os.environ["CUDA_VISIBLE_DEVICES"]='1,3'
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
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler
from filter import *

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
            # slide_file_path = row['wsi_file_name']
            # h5_file_path = row['wsi_path_file_name']
            # slide_file_path = row['wsi_file_path'] 
            slide_file_name = row['wsi_file_name']
            # h5_file_path = row['h5_patch_wsi_file_path'] 
            # print('h5_file_path', h5_file_path)
            # exit()
            npy_path = os.path.join(self.root_path, slide_file_name, 'all.npy')
            npy_paths.append(npy_path)
            rna_datas.append(rna_data)
            labels.append(label)
            slide_file_names.append(slide_file_name)
            
        def process_patch(npy_path, label, rna_data, slide_file_name):
            # if not os.path.exists(npy_path):
            #     #print("*****")
            #     continue
            try:
                all_imgs = np.load(npy_path)
                n_patches = all_imgs.shape[0]
                #print("*******", n_patches)
                # random selected idx
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                # random.seed(42)     # only for gen tokens ##################
                n_patches_index = random.sample(n_patches, n_selected)
                
                # random selected patches
                selected_patches = all_imgs[n_patches_index]
                # n_patches_selected = all_imgs_selected.shape[0]
                # images_list = np.array_split(all_imgs_selected, n_patches_selected, axis=0)
                del all_imgs
                
                return (
                        [patch for patch in selected_patches],
                        [rna_data] * n_selected,
                        [label] * n_selected,
                        [slide_file_name] * n_selected
                    ) 
            except:
                print('error path', npy_path)
                return [], [], [], []

        # 使用线程池并行处理
        from itertools import chain

        results = []
        with ThreadPoolExecutor(max_workers=min(2, os.cpu_count() or 4)) as executor:
            futures = executor.map(process_patch, npy_paths, labels, rna_datas, slide_file_names)
            for patches_list, rnas_list, labels_list, names_list in tqdm(futures, total=len(npy_paths)):
                self.images.extend(patches_list)
                self.rna_data_arrays.extend(rnas_list)
                self.labels.extend(labels_list)
                self.filenames.extend(names_list)
                
        #print(len(self.images))
        # del all_imgs, valid_images
        #exit()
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
        
        # with h5py.File(self.paths[idx], "r") as f:
        #     image = f[str(self.images[idx])][:]
        image = self.images[idx] #[256,256,3]

        image = self.filter_image_cast_to_tensor(image)
        rna_data = self.rna_data_arrays[idx]
        # print('rna_data', rna_data.shape)
        wsi_name = self.filenames[idx]
        if image == None:
            #raise InvalidFileException("Invalid file found, skipping")
            out = {
                'image': image,
                'rna_data': rna_data,
                'labels': self.labels[idx],
                'wsi_name': wsi_name
            }
        else:
            out = {
                'image': self.transforms(image),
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
    transform_train = None
    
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
                                #quick=True, ##########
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