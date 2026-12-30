#%%
import numpy as np
import os
from tqdm import tqdm
import pandas as pd

def load_symbols(exps=None, root_dir='semantic_symbols'):
    """
    Backbone Types: 
        i) 'CCVVCC (tf)': Backbone based on "On the Role of ViT...", Yoo et. al.
            This backbone is used when training in tensorflow, with 32x32 CIFAR10 images
            CITATION : On the Role
            
        ii) 'CNN (tiny)': Backbone based on "ELIC", small encoder architecture.
            This backbone contains 4 downsampling conv. layers, with 'single' residual CNN blocks between each.
            [conv - CNN - conv - CNN - conv - CNN - conv]
            CITATION : ELIC
            
            
    Datasets:
        CIFAR10: We used 50k train set images and 10k test set images. Images are not shuffled
                 -> (10000, 32, 32, 3)
        ImageNet: We picked largest 8000 images from the ImageNet-1k dataset. We randomly cropped into 256 x 256
                  This idea is from "ELIC" <CITATION : ELIC>
                 -> (8000, 256, 256, 3)
        Kodak: Kodak dataset is basically 512 x 768 or 768 x 512, which can be easily devided into 256 x 256 patches 
               The images are divided into 6 patches, then fed to the encoder.
                 -> (144, 256, 256, 3)
        
    Parameters:
        spp: Symbol per Pixel. Can be calculated as (num pixels / num complex symbols). We have 0.125, 0.25, 0.5
             For CIFAR-trained model, C = [4, 8, 16]. For ImageNet-trained model, C = [32, 64, 128]
        snrdB: AWGN channel condition. We have 0, 10, 20dB
            
            
    Numpy Array Shapes:
        The shape of each array is basically (B, H, W, C)
        
        Model     Symbol dataset | Symbol shape        | Explanation
        CIFAR10   CIFAR10        | (10000, 8, 8, C)    | 
        CIFAR10   ImageNet       | (512000, 8, 8, C)   |   8000 * 64(num_patches) = 512000
        CIFAR10   Kodak          | (9216, 32, 32, 3)   |    144 * 64(num_patches) = 9216
        ImageNet  CIFAR10        | (156, 16, 16, C)    | 10000 // 64(num_patches) = 156
        ImageNet  ImageNet       | (8000, 16, 16, C)   |
        ImageNet  Kodak          | (144, 16, 16, C)    |
    """

    if exps is None:
        exps = []
        for ds in ('cifar', 'imgnt'):
            for snr in ('0dB', '10dB', '20dB'):
                for spp in ('o125', 'o25', 'o5'):
                    exp = f"{ds}_{snr}_{spp}"
                    exps.append(exp)
    elif isinstance(exps, str):
        exps = [exps]
        
    exp_caption = {
        "cifar": "CIFAR10 (32x32)",
        "imgnt": "ImageNet (256x256)",
        "kodak": "Kodak (256x256)",
    }
    
    data = []
    for exp in tqdm(exps):
        for ds in ("cifar", "imgnt", "kodak"):
            symbol = np.load(os.path.join(root_dir, f"{exp}|sym_{ds}.npy"), mmap_mode='r')
            train_ds, snrdB, spp = exp.split('_')
            snrdB = int(snrdB.strip("dB"))
            spp = float("0." + spp.strip("o"))
            data.append({
                "symbol_type":     f"{exp}_sym_{ds}",
                "symbol":          symbol, 
                "sym_shape":       symbol.shape, 
                "exp":             exp,
                "backbone":        "CCVVCC" if train_ds == 'cifar' else "CNN_tiny", 
                "spp":             spp,
                "snrdB":           snrdB, 
                "trained_dataset": exp_caption[train_ds],
                "symbol_dataset":  exp_caption[ds],    
            })
            
    data = pd.DataFrame(data).set_index("symbol_type")
    return data

# # #%%
# data = load_symbols()
# print(data.drop(columns=["symbol"]))
# print("")

# # Get total symbol data
# symbol_data = data.loc["cifar_0dB_o125_sym_cifar"]
# print(symbol_data)
# print(symbol_data.loc["symbol"].shape)
# print("")

# # Get only symbol 
# print(data.loc["cifar_0dB_o125_sym_cifar", "symbol"].shape)
# print("")