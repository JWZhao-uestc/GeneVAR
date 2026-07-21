import os
import random
import pickle
import sys

import numpy as np
from torch.utils.data import Dataset
from torchvision.io import read_image
import pandas as pd
from PIL import Image
import torch
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import lmdb
import lz4framed
import cv2
import h5py
from concurrent.futures import ThreadPoolExecutor
from types_ import *
from filter import *

class InvalidFileException(Exception):
    pass

class PatchBagRNADataset(Dataset):
    def __init__(self, patch_data_path: str, rna_csv_path: str, img_size:int , 
                    transforms=None, max_patch_per_wsi=400, bag_size=20,
                    quick=None, labels=False):
        self._patch_data_path = patch_data_path
        self._rna_csv_path = rna_csv_path
        self._img_size = img_size
        self.bag_size = bag_size
        self._transforms = transforms
        self._max_patch_per_wsi = max_patch_per_wsi
        self._quick = quick
        self._labels = labels
        self.data = {}
        self.index = []
        self._preprocess()

    def _preprocess(self):
        self.data, self.index = get_data_rna_bag_wsi(self._rna_csv_path,
                self._patch_data_path, self._max_patch_per_wsi, self.bag_size,
                self._quick, self._labels)

    def __len__(self):
        return len(self.index)
    
    def __getitem__(self, idx):
        (WSI, i) = self.index[idx]
        imgs = []
        item = self.data[WSI].copy()
        for patch in item['images'][i:i + self.bag_size]:
            with open(patch, 'rb') as f:
                img = Image.open(f).convert('RGB')
            if self._transforms is not None:
                img = self._transforms(img)
            imgs.append(img)
        img = torch.stack(imgs,dim=0)
        item['patch_bag'] = img
        return item

def get_data_rna_bag_wsi(csv_path, patch_path:str , limit: int, bag_size: int, quick=None, labels=False):
    dataset = {}
    index = []
    if type(csv_path) == str:
        data = pd.read_csv(csv_path)
    else:
        data = csv_path
    
    if quick is not None:
        data = data.loc[data['wsi_file_name'].isin(quick)]

    for _, row in tqdm(data.iterrows()):
        WSI = row['wsi_file_name']
        rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
        rna_data = torch.tensor(rna_data, dtype=torch.float32)
        label = row['Labels']
        label = torch.tensor(label, dtype=torch.int64)

        new_row = dict()
        new_row['WSI'] = WSI
        new_row['rna_data'] = rna_data
        new_row['label'] = label
    
        n_patches = sum(1 for _ in open(os.path.join(patch_path, WSI, 'loc.txt'))) - 2
        images = [os.path.join(patch_path, WSI, WSI + "_patch_{}.jpeg".format(i)) for i in
                  range(n_patches)]

        if limit is not None:
            images = images[:limit]
        new_row['images'] = images
        new_row['n_images'] = len(images)
        
        dataset[WSI] = {}
        dataset[WSI] = {w.lower(): new_row[w] for w in new_row.keys()}

        for k in range(len(images) // bag_size):
            index.append((WSI, bag_size * k))

    return dataset, index

class PatchBagDataset(Dataset):
    def __init__(self, patch_data_path, csv_path, img_size, transforms=None, bag_size=40,
            max_patches_total=300, quick=False):
        self.patch_data_path = patch_data_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.transforms = transforms
        self.bag_size = bag_size
        self.max_patches_total = max_patches_total
        self.quick = quick
        self.data = {}
        self.index = []
        self._preprocess()

    def _preprocess(self):
        if type(self.csv_path) == str:
            csv_file = pd.read_csv(self.csv_path)
        else:
            csv_file = self.csv_path
        
        if self.quick:
            csv_file = csv_file.sample(150)
        
        for i, row in tqdm(csv_file.iterrows()):
            row = row.to_dict()
            WSI = row['wsi_file_name']
            n_patches = sum(1 for _ in open(os.path.join(self.patch_data_path, WSI, 'loc.txt'))) - 2
            n_patches = min(n_patches, self.max_patches_total)
            images = [os.path.join(self.patch_data_path, WSI, WSI + '_patch_{}.jpeg'.format(i)) for i in range(n_patches)]
            self.data[WSI] = {w.lower(): row[w] for w in row.keys()}
            self.data[WSI].update({'WSI': WSI, 'images': images, 'n_images': len(images)})
            for k in range(len(images) // self.bag_size):
                self.index.append((WSI, self.bag_size * k))

    def shuffle(self):
        for k in self.data.keys():
            wsi_row = self.data[k]
            np.random.shuffle(wsi_row['images'])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        filenames = []
        (WSI, i) = self.index[idx]
        filenames.append(WSI)
        imgs = []
        row = self.data[WSI]
        for patch in row['images'][i:i + self.bag_size]:
            #with open(patch, 'rb') as f:
                #img = Image.open(f).convert('RGB')
            img = read_image(patch)
            imgs.append(img)
        img = torch.stack(imgs, dim=0)

        return img, filenames

class PatchDataset(Dataset):
    def __init__(self, patch_data_path, csv_path, img_size, transforms=None,
            max_patches_total=300, quick=False, le=None):
        self.patch_data_path = patch_data_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.transforms = transforms
        self.max_patches_total = max_patches_total
        self.quick = quick
        self.keys = []
        self.images = []
        self.filenames = []
        self.labels = []
        self.lmdbs_path = []
        self.le = le
        self._preprocess()

    def _preprocess(self):
        if type(self.csv_path) == str:
            csv_file = pd.read_csv(self.csv_path)
            csv_file['patch_data_path'] = [self.patch_data_path] * csv_file.shape[0]
            csv_file['labels'] = [0] * csv_file.shape[0]
        else:
            csv_file = self.csv_path
        
        if self.quick:
            csv_file = csv_file.sample(10)
        
        for i, row in tqdm(csv_file.iterrows()):
            row = row.to_dict()
            WSI = row['wsi_file_name']
            '''
            label = np.asarray(row['labels'])
            if self.le is not None:
                label = self.le.transform(label.reshape(-1,1))
            label = torch.tensor(label, dtype=torch.float32)
            '''
            #label = label.flatten()
            project = row['tcga_project'] 
            if not os.path.exists(os.path.join('../../Roche-TCGA/'+project+self.patch_data_path, WSI)):
                print('Not exist {}'.format(os.path.join('../'+project+self.patch_data_path, WSI)))
                continue
            path = os.path.join('../../Roche-TCGA/'+project+self.patch_data_path, WSI, WSI)
            try:
                lmdb_connection = lmdb.open(path,
                                            subdir=False, readonly=True, 
                                            lock=False, readahead=False, meminit=False)
            except:
                path = path + '.db'
                try:
                    lmdb_connection = lmdb.open(path,
                                                subdir=False, readonly=True, 
                                                lock=False, readahead=False, meminit=False)
                except:
                    continue
            try:
                with lmdb_connection.begin(write=False) as lmdb_txn:
                    n_patches = lmdb_txn.stat()['entries'] - 1
                    keys = pickle.loads(lz4framed.decompress(lmdb_txn.get(b'__keys__')))
                #n_patches = sum(1 for _ in open(os.path.join(data_path, WSI, 'loc.txt'))) - 2
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                n_patches_index = random.sample(n_patches, n_selected)
            
            except Exception as e:
                print(e)
                continue   

            for i in n_patches_index:
                #self.images.append(os.path.join(data_path, WSI, WSI + '_patch_{}.png'.format(i)))
                self.images.append(i)
                self.filenames.append(WSI)
                self.labels.append(project)
                self.lmdbs_path.append(path)
                self.keys.append(keys[i])

    def decompress_and_deserialize(self, lmdb_value: Any):
        try:
            img_name, img_arr, img_shape = pickle.loads(lz4framed.decompress(lmdb_value))
        except Exception as e:
            print(e)
            return None
        image = np.frombuffer(img_arr, dtype=np.uint8).reshape(img_shape)
        image = np.copy(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image).permute(2,0,1)
     
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        lmdb_connection = lmdb.open(self.lmdbs_path[idx],
                                        subdir=False, readonly=True, 
                                        lock=False, readahead=False, meminit=False)
        
        with lmdb_connection.begin(write=False) as txn:
            lmdb_value = txn.get(self.keys[idx])

        image = self.decompress_and_deserialize(lmdb_value)

        if image == None:
            print(self.lmdbs_path[idx])
            return None

        out = {
            'image': self.transforms(image),
            'label': self.labels[idx]
        }
        return out

class PatchRNADataset(Dataset):
    def __init__(self, patch_data_path, csv_path, img_size, transforms=None,
            max_patches_total=300, quick=False, le=None, step=0, batch_size = 64):
        self.patch_data_path = patch_data_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.transforms = transforms
        self.max_patches_total = max_patches_total
        self.start_index = step*batch_size
        self.quick = quick
        self.keys = []
        self.images = []
        self.filenames = []
        self.labels = []
        self.lmdbs_path = []
        self.rna_data_arrays = []
        self.le = le
        self._preprocess()

    def _preprocess(self):
        if type(self.csv_path) == str:
            csv_file = pd.read_csv(self.csv_path)
            csv_file['patch_data_path'] = [self.patch_data_path] * csv_file.shape[0]
            csv_file['labels'] = [0] * csv_file.shape[0]
        else:
            csv_file = self.csv_path
        
        if self.quick:
            csv_file = csv_file.sample(10)
        
        for i, row in tqdm(csv_file.iterrows()):
            WSI = row['wsi_file_name']
            rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
            rna_data = torch.tensor(rna_data, dtype=torch.float32)
            #data_path = row['patch_data_path']
            #label = np.asarray(row['Labels'])
            '''
            if self.le is not None:
                label = self.le.transform(label.reshape(-1,1))
            label = torch.tensor(label, dtype=torch.float32)'''
            #label = label.flatten() 
            project = row['tcga_project']
            project = str(project) 
            if not os.path.exists(os.path.join('../'+project+self.patch_data_path, WSI)):
                print('Not exist {}'.format(os.path.join('../'+project+self.patch_data_path, WSI)))
                continue
            path = os.path.join('../'+project+self.patch_data_path, WSI, WSI)
            try:
                lmdb_connection = lmdb.open(path,
                                            subdir=False, readonly=True, 
                                            lock=False, readahead=False, meminit=False)
            except:
                path = path + '.db'
                try:
                    lmdb_connection = lmdb.open(path,
                                                subdir=False, readonly=True, 
                                                lock=False, readahead=False, meminit=False)
                except:
                    continue
            try:
                with lmdb_connection.begin(write=False) as lmdb_txn:
                    n_patches = lmdb_txn.stat()['entries'] - 1
                    keys = pickle.loads(lz4framed.decompress(lmdb_txn.get(b'__keys__')))
                #n_patches = sum(1 for _ in open(os.path.join(data_path, WSI, 'loc.txt'))) - 2
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                n_patches_index = random.sample(n_patches, n_selected)
                '''final_indexes = []
                for index in n_patches_index:
                    with lmdb_connection.begin(write=False) as txn:
                        lmdb_value = txn.get(keys[index])

                    image = self.decompress_and_deserialize(lmdb_value)
                    if image != None:
                        final_indexes.append(index)'''

            except Exception as e:
                print(e)
                print(path)
                continue  
            #self.keys.append(keys)
            #self.random_index.append(n_patches_index)

            for i in n_patches_index:
                #self.images.append(os.path.join(data_path, WSI, WSI + '_patch_{}.png'.format(i)))
                self.images.append(i)
                self.filenames.append(WSI)
                self.labels.append(project)
                self.lmdbs_path.append(path)
                self.keys.append(keys[i])
                self.rna_data_arrays.append(rna_data)

    def decompress_and_deserialize(self, lmdb_value: Any):
        try:
            img_name, img_arr, img_shape = pickle.loads(lz4framed.decompress(lmdb_value))
        except:
            return None
        image = np.frombuffer(img_arr, dtype=np.uint8).reshape(img_shape)
        image = np.copy(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return torch.from_numpy(image).permute(2,0,1)

        # filtering steps
        '''grad = getGradientMagnitude(image)
        unique, counts = np.unique(grad, return_counts=True)

        amt = 15
        perc = 50

        re
        #if (counts[np.argwhere(unique<=amt)].sum() < 256*256*perc) and not filter_pen_marked(image):
        #    return torch.from_numpy(image).permute(2,0,1)
        #else:
        #    return None'''
     
    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        if self.start_index != 0:
            idx = (self.start_index+idx)%len(self.images)
        lmdb_connection = lmdb.open(self.lmdbs_path[idx],
                                        subdir=False, readonly=True, 
                                        lock=False, readahead=False, meminit=False)
        
        with lmdb_connection.begin(write=False) as txn:
            lmdb_value = txn.get(self.keys[idx])

        image = self.decompress_and_deserialize(lmdb_value)
        rna_data = self.rna_data_arrays[idx]
        if image == None:
            #raise InvalidFileException("Invalid file found, skipping")
            print(self.lmbd_path[idx])
            out = {
                'image': image,
                'rna_data': rna_data,
                'labels': self.labels[idx]
            }
        else:
            out = {
                'image': self.transforms(image),
                'rna_data': rna_data,
                'labels': self.labels[idx]
            }
        return out
        #return read_image(self.images[idx]), self.labels[idx]

class PatchRNADatasetHDF5(Dataset):
    def __init__(self, patch_data_path, csv_path, img_size, transforms=None,
            max_patches_total=300, quick=False, le=None, step=0, batch_size = 64,
            full_path = None):
        self.patch_data_path = patch_data_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.transforms = transforms
        self.max_patches_total = max_patches_total
        self.start_index = step*batch_size
        self.quick = quick
        self.full_path = full_path
        self.keys = []
        self.images = []
        self.filenames = []
        self.labels = []
        self.paths = []
        self.rna_data_arrays = []
        self.le = le
        self._preprocess()

    def _preprocess(self):
        # print('type(self.csv_path)', type(self.csv_path))
        if type(self.csv_path) == str:
            csv_file = pd.read_csv(self.csv_path)
            csv_file['patch_data_path'] = [self.patch_data_path] * csv_file.shape[0]
            csv_file['labels'] = [0] * csv_file.shape[0]
        else:
            # print("#########")
            csv_file = self.csv_path
        
        if self.quick:
            csv_file = csv_file.sample(10)
        
        for i, row in tqdm(csv_file.iterrows()):
            WSI = row['wsi_file_name']
            rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
            rna_data = torch.tensor(rna_data, dtype=torch.float32)
            #data_path = row['patch_data_path']
            #label = np.asarray(row['Labels'])
            '''
            if self.le is not None:
                label = self.le.transform(label.reshape(-1,1))
            label = torch.tensor(label, dtype=torch.float32)'''
            #label = label.flatten() 
            project = row['tcga_project']
            project = str(project) 
            # print(os.path.join(self.full_path, project+self.patch_data_path, WSI)) #../Patches/_Patches256x256_hdf5/TCGA-CESC/TCGA-C5-A8ZZ-01Z-00-DX1.DD2D0761-66A0-4823-A922-FDF4ABA0AC34
            # exit()
            if not os.path.exists(os.path.join(self.full_path, project+self.patch_data_path, WSI)):
                #print('Not exist {}'.format(os.path.join('../'+project+self.patch_data_path, WSI)))
                continue
            path = os.path.join(self.full_path,project+self.patch_data_path, WSI, WSI+'.h5')
            print(path)
            try:
                with h5py.File(path, "r") as f:
                    print("*****", f.keys())
                    # print(f['coords'][()])
                    patches = f['patches'][()]
                    n_patches = patches.shape[0]
                    print('n_patches', n_patches)
            
            except Exception as e:
                continue
            try:
                
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                n_patches_index = random.sample(n_patches, n_selected)

            except Exception as e:
                continue  
            #self.keys.append(keys)
            #self.random_index.append(n_patches_index)

            for i in n_patches_index:
                #self.images.append(os.path.join(data_path, WSI, WSI + '_patch_{}.png'.format(i)))
                self.images.append(patches[i]) #############  FIXME
                self.filenames.append(WSI)
                self.labels.append(project)
                self.paths.append(path)
                self.rna_data_arrays.append(rna_data)
            # print("*&*&*&*&", len(self.images))
            # print(self.filenames)
            # print(self.paths)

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
        #return read_image(self.images[idx]), self.labels[idx]

class Whole_Slide_Bag_FP(Dataset):
    def __init__(self,
        csv_file,
        max_patches_total,
        pretrained=False,
        custom_transforms=None,
        custom_downsample=1,
        target_patch_size=-1,
        quick=False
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
                    self.rna_data_arrays.extend([rna_data] * len(valid_images))
                    self.filenames.extend([os.path.basename(slide_file_path)] * len(valid_images))
                    self.labels.extend([label] * len(valid_images))
                    # region
                    # for idx in n_patches_index:   
                    #     coord = np.asarray(dset[idx])
                    #     while True:
                    #         try:
                    #             img = wsi.read_region(coord, temp_patch_level, (temp_patch_size, temp_patch_size)).convert('RGB')
                    #             img = np.array(img)
                                
                    #             break
                    #         except:
                    #             temp_patch_level, temp_patch_size = temp_patch_level+1, temp_patch_size//2
                    #             print('index error:', idx)
                        
                    #     self.images.append(img)  
                    #     self.rna_data_arrays.append(rna_data)
                    #     self.filenames.append(slide_file_path.split('/')[-1]) 
                    #     self.labels.append(label) 
                    # endregion
            else:
                from glob import glob
                img_paths = glob(os.path.join(slide_file_path, '*/*.jpg')) + glob(os.path.join(slide_file_path, '*/*.jpeg'))
                n_patches = len(img_paths)
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                n_patches_index = random.sample(n_patches, n_selected)
                # self.length += n_selected
                for idx in n_patches_index:   
                    
                    img = cv2.imread(img_paths[idx])
                    img = cv2.resize(img, (256,256))
                    # if target_patch_size is not None:
                    #     img = img.resize(self.target_patch_size)
                    # img = self.roi_transforms(img).unsqueeze(0)
                    # print('img', type(img), img.shape)
                    # image_sets.append(img)
                    self.images.append(img)  
                    self.rna_data_arrays.append(rna_data)
                    self.filenames.append(slide_file_path.split('/')[-1]) 
                    self.labels.append(label) 
                
                    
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
    #region
    # def summary(self):
    #     hdf5_file = h5py.File(self.file_path, "r")
    #     dset = hdf5_file['coords']
    #     print(dset)
    #     for name, value in dset.attrs.items():
    #         print(name, value)

    #     print('\nfeature extraction settings')
    #     print('target patch size: ', self.target_patch_size)
    #     print('pretrained: ', self.pretrained)
    #     print('transformations: ', self.roi_transforms)

    # def __getitem__(self, idx):
    #     with h5py.File(self.file_path,'r') as hdf5_file:
    #         coord = np.asarray(hdf5_file['coords'][idx])
    #         # label = np.asarray(hdf5_file['labels'][idx])
        
    #     temp_patch_level, temp_patch_size = self.patch_level, self.patch_size
    #     # if idx%100==0:print('index current:', idx)
    #     while True:
    #         try:
    #             img = self.wsi.read_region(coord, temp_patch_level, (temp_patch_size, temp_patch_size)).convert('RGB')
    #             break
    #         except:
    #             temp_patch_level, temp_patch_size = temp_patch_level+1, temp_patch_size//2
    #             print('index error:', idx)

    #             # img = Image.new('RGB', (self.patch_size, self.patch_size), (255, 255, 255))

    #         # img = self.wsi.read_region(coord, self.patch_level+1, (self.patch_size, self.patch_size)).convert('RGB')
    #     # img = self.wsi.read_region(coord, 0, (self.patch_size*2, self.patch_size*2)).convert('RGB')
    #     # print(coord,label)

    #     # img = img.resize(self.patch_size)
    #     if self.target_patch_size is not None:
    #         img = img.resize(self.target_patch_size)
    #     img = self.roi_transforms(img).unsqueeze(0)
    #     #
    #     return img, coord
    #endregion
    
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



class PatchBagRNADatasetHDF5(Dataset):
    def __init__(self, patch_data_path, csv_path, img_size, transforms=None,
            max_patches_total=300, quick=False, le=None, step=0, batch_size = 64,
            full_path = None):
        self.patch_data_path = patch_data_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.transforms = transforms
        self.max_patches_total = max_patches_total
        self.start_index = step*batch_size
        self.quick = quick
        self.full_path = full_path
        self.keys = []
        self.images = []
        self.filenames = []
        self.labels = []
        self.paths = []
        self.rna_data_arrays = []
        self.le = le
        self._preprocess()

    def _preprocess(self):
        if type(self.csv_path) == str:
            csv_file = pd.read_csv(self.csv_path)
            csv_file['patch_data_path'] = [self.patch_data_path] * csv_file.shape[0]
            csv_file['labels'] = [0] * csv_file.shape[0]
        else:
            csv_file = self.csv_path
        
        if self.quick:
            csv_file = csv_file.sample(10)
        
        for i, row in tqdm(csv_file.iterrows()):
            WSI = row['wsi_file_name']
            rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
            rna_data = torch.tensor(rna_data, dtype=torch.float32)
            project = row['tcga_project']
            project = str(project) 
            if not os.path.exists(os.path.join(self.full_path,project+self.patch_data_path, WSI)):
                #print('Not exist {}'.format(os.path.join('../'+project+self.patch_data_path, WSI)))
                continue
            path = os.path.join(self.full_path,project+self.patch_data_path, WSI, WSI+'.h5')
            try:
                with h5py.File(path, "r") as f:
                    n_patches = f['num_patches'][()]
            
            except Exception as e:
                continue
            try:
                
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                n_patches_index = random.sample(n_patches, n_selected)

            except Exception as e:
                continue  
            #self.keys.append(keys)
            #self.random_index.append(n_patches_index)

           
            self.images.append(n_patches_index)
            self.filenames.append(WSI)
            self.labels.append(project)
            self.paths.append(path)
            self.rna_data_arrays.append(rna_data)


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
        
        images = []
        with h5py.File(self.paths[idx], "r") as f:
            for i in self.images[idx]:
                image = f[str(i)][:]
                image = self.filter_image_cast_to_tensor(image)
                if image != None:
                    images.append(image)

        images = torch.stack(images)
        rna_data = self.rna_data_arrays[idx]
        wsi_name = self.filenames[idx]
        if image == None:
            #raise InvalidFileException("Invalid file found, skipping")
            out = {
                'image': images,
                'rna_data': rna_data,
                'labels': self.labels[idx],
                'wsi_name': wsi_name
            }
        else:
            out = {
                'image': self.transforms(images),
                'rna_data': rna_data,
                'labels': self.labels[idx],
                'wsi_name': wsi_name
            }
        return out

class PatchLabelDatasetHDF5(Dataset):
    def __init__(self, patch_data_path, csv_path, img_size, transforms=None,
            max_patches_total=300, quick=False, le=None, step=0, batch_size = 64):
        self.patch_data_path = patch_data_path
        self.csv_path = csv_path
        self.img_size = img_size
        self.transforms = transforms
        self.max_patches_total = max_patches_total
        self.start_index = step*batch_size
        self.quick = quick
        self.keys = []
        self.images = []
        self.filenames = []
        self.labels = []
        self.paths = []
        self.rna_data_arrays = []
        self.le = le
        self.num_labels = 0
        self.one_hot_dict = {}
        self._preprocess()

    def _preprocess(self):
        if type(self.csv_path) == str:
            csv_file = pd.read_csv(self.csv_path)
            csv_file['patch_data_path'] = [self.patch_data_path] * csv_file.shape[0]
            csv_file['labels'] = [0] * csv_file.shape[0]
        else:
            csv_file = self.csv_path
        
        if self.quick:
            csv_file = csv_file.sample(10)
        
        # create one_hot_encoding vector 
        tcga_projects = np.unique(csv_file['tcga_project'].values)
        self.num_labels = len(tcga_projects)
        for proj_num, project in enumerate(tcga_projects):
            self.one_hot_dict[str(project)] = int(proj_num)
        
        for i, row in tqdm(csv_file.iterrows()):
            WSI = row['wsi_file_name']
            #rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
            #rna_data = torch.tensor(rna_data, dtype=torch.float32)
            #data_path = row['patch_data_path']
            #label = np.asarray(row['Labels'])
            '''
            if self.le is not None:
                label = self.le.transform(label.reshape(-1,1))
            label = torch.tensor(label, dtype=torch.float32)'''
            #label = label.flatten() 
            project = row['tcga_project']
            project = str(project) 
            if not os.path.exists(os.path.join('../'+project+self.patch_data_path, WSI)):
                #print('Not exist {}'.format(os.path.join('../'+project+self.patch_data_path, WSI)))
                continue
            path = os.path.join('../'+project+self.patch_data_path, WSI, WSI+'.h5')
            try:
                with h5py.File(path, "r") as f:
                    n_patches = f['num_patches'][()]
            
            except Exception as e:
                continue
            try:
                
                n_selected = min(n_patches, self.max_patches_total)
                n_patches= list(range(n_patches))
                n_patches_index = random.sample(n_patches, n_selected)

            except Exception as e:
                continue  
            #self.keys.append(keys)
            #self.random_index.append(n_patches_index)

            for i in n_patches_index:
                #self.images.append(os.path.join(data_path, WSI, WSI + '_patch_{}.png'.format(i)))
                self.images.append(i)
                self.filenames.append(WSI)
                self.labels.append(project)
                self.paths.append(path)
                #self.rna_data_arrays.append(rna_data)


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
        
        with h5py.File(self.paths[idx], "r") as f:
            image = f[str(self.images[idx])][:]

        image = self.filter_image_cast_to_tensor(image)
        project = self.labels[idx]

        # convert to one_hot_encoding vector
        rna_data = np.zeros(self.num_labels)
        rna_data[self.one_hot_dict[project]] = 1
        rna_data = torch.tensor(rna_data, dtype=torch.float32)
        
        if image == None:
            #raise InvalidFileException("Invalid file found, skipping")
            out = {
                'image': image,
                'rna_data': rna_data,
                'labels': self.labels[idx]
            }
        else:
            out = {
                'image': self.transforms(image),
                'rna_data': rna_data,
                'labels': self.labels[idx]
            }
        return out

class FeatureDataset(Dataset):
    def __init__(self, csv_path, quick=False, return_project=False, num_labels=5):
        self._csv_path = csv_path
        self.data = None
        self.quick = quick
        self.return_project = return_project
        self.num_labels = num_labels
        self.one_hot_dict = {
            'C16': 0,
            'TCGA-USCLC': 1,
            'BRACS': 2,
            }
        self._preprocess()

    def _preprocess(self):
        self.data = self.get_data_rna(self._csv_path, self.quick)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

    def get_data_rna(self, csv_path, quick=False):
        dataset = []

        if type(csv_path) == str:
            print('Working with dataset {}'.format(csv_path))
            data = pd.read_csv(csv_path)
        else:
            data = csv_path

        if quick:
            data = data.sample(10)
        for _, row in tqdm(data.iterrows()):
            project = row['tcga_project']
            project = str(project) 
            if self.return_project:
                # convert to one_hot_encoding vector
                rna_data = np.zeros(self.num_labels)
                rna_data[self.one_hot_dict[project]] = 1
                rna_data = torch.tensor(rna_data, dtype=torch.float32)
            else:
                rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
                rna_data = torch.tensor(rna_data, dtype=torch.float32)
                #print('rna_data', rna_data)
            wsi_name = str(row['wsi_file_name'])
            wsi_name = wsi_name.split('/')[-1].split('.')[0]
            item = {'rna_data': rna_data, 'labels': project, 'wsi_name': wsi_name}
            dataset.append(item)

        return dataset

class RNADataset(Dataset):
    def __init__(self, csv_path, sample_per_rna, quick=False, return_project=False, num_labels=5):
        self._csv_path = csv_path
        self.data = None
        self.quick = quick
        self.return_project = return_project
        self.num_labels = num_labels
        self.sample_per_rna = sample_per_rna
        self.one_hot_dict = {
            'TCGA-CESC': 0,
            'TCGA-COAD': 1,
            'TCGA-GBM': 2,
            'TCGA-KIRP': 3,
            'TCGA-LUAD': 4
            }
        self._preprocess()

    def _preprocess(self):
        self.data = self.get_data_rna(self._csv_path, self.quick)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

    def get_data_rna(self, csv_path, quick=False):
        dataset = []

        if type(csv_path) == str:
            print('Working with dataset {}'.format(csv_path))
            data = pd.read_csv(csv_path)
        else:
            data = csv_path

        if quick:
            data = data.sample(10)
        for _, row in tqdm(data.iterrows()):
            project = row['tcga_project']
            project = str(project) 
            if self.return_project:
                # convert to one_hot_encoding vector
                rna_data = np.zeros(self.num_labels)
                rna_data[self.one_hot_dict[project]] = 1
                rna_data = torch.tensor(rna_data, dtype=torch.float32)
            else:
                rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
                rna_data = torch.tensor(rna_data, dtype=torch.float32)
            
            wsi_name = str(row['wsi_file_name'])

            item = [{'rna_data': rna_data, 'labels': project, 'wsi_name': wsi_name}] * self.sample_per_rna
            
            dataset.extend(item)

        return dataset


# region
# class RNADataset(Dataset):
#     def __init__(self, csv_path, quick=False, return_project=False, num_labels=5):
#         self._csv_path = csv_path
#         self.data = None
#         self.quick = quick
#         self.return_project = return_project
#         self.num_labels = num_labels
#         self.one_hot_dict = {
#             'TCGA-CESC': 0,
#             'TCGA-COAD': 1,
#             'TCGA-GBM': 2,
#             'TCGA-KIRP': 3,
#             'TCGA-LUAD': 4
#             }
#         self._preprocess()

#     def _preprocess(self):
#         self.data = self.get_data_rna(self._csv_path, self.quick)

#     def __len__(self):
#         return len(self.data)
    
#     def __getitem__(self, idx):
#         return self.data[idx]

#     def get_data_rna(self, csv_path, quick=False):
#         dataset = []

#         if type(csv_path) == str:
#             print('Working with dataset {}'.format(csv_path))
#             data = pd.read_csv(csv_path)
#         else:
#             data = csv_path

#         if quick:
#             data = data.sample(10)
#         for _, row in tqdm(data.iterrows()):
#             project = row['tcga_project']
#             project = str(project) 
#             if self.return_project:
#                 # convert to one_hot_encoding vector
#                 rna_data = np.zeros(self.num_labels)
#                 rna_data[self.one_hot_dict[project]] = 1
#                 rna_data = torch.tensor(rna_data, dtype=torch.float32)
#             else:
#                 rna_data = row[[x for x in row.keys() if 'rna_' in x]].values.astype(np.float32)
#                 rna_data = torch.tensor(rna_data, dtype=torch.float32)
            
#             wsi_name = str(row['wsi_file_name'])

#             item = {'rna_data': rna_data, 'labels': project, 'wsi_name': wsi_name}
#             dataset.append(item)

#         return dataset
#
def normalize_dfs(train_df, val_df, test_df, labels=False, norm_type='standard'):
    def _get_log(x):
        # trick to take into account zeros
        x = np.log(x.replace(0, np.nan))
        return x.replace(np.nan, 0)
    # get list of columns to scale
    rna_columns = [x for x in train_df.columns if 'rna_' in x]
    
    
    # log transform
    train_df[rna_columns] = train_df[rna_columns].apply(_get_log)
    val_df[rna_columns] = val_df[rna_columns].apply(_get_log)
    test_df[rna_columns] = test_df[rna_columns].apply(_get_log)
    
    
    train_df = train_df[rna_columns+['wsi_file_name', 'tcga_project']]
    val_df = val_df[rna_columns+['wsi_file_name', 'tcga_project']]
    test_df = test_df[rna_columns+['wsi_file_name', 'tcga_project']]
    
    rna_values = train_df[rna_columns].values

    if norm_type == 'standard':
        scaler = StandardScaler()
    elif norm_type == 'minmax':
        scaler = MinMaxScaler(feature_range=(0,1))
    rna_values = scaler.fit_transform(rna_values)

    train_df[rna_columns] = rna_values
    test_df[rna_columns] = scaler.transform(test_df[rna_columns].values)
    val_df[rna_columns] = scaler.transform(val_df[rna_columns].values)

    return train_df, val_df, test_df, scaler
