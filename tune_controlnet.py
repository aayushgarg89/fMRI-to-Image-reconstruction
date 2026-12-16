#!/usr/bin/env python
# coding: utf-8

# # Inference with Control Net


# # Dependencies & Defining Color Palatte


#import libraries & dependencies
import numpy as np
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation
from PIL import Image
import numpy as np
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image

import os
import torch
from torch.utils.data import DataLoader

# For class segmentation
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation, CLIPVisionModelWithProjection, CLIPImageProcessor
import numpy as np
from PIL import Image
from collections import defaultdict
import h5py
from tqdm.auto import tqdm

# For CNN network
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import json
import time

#Paths for PACE:
DATA_DIR = os.path.expanduser("~/scratch/cn_project/data")   # Mac: "." with your old subfolders
OUT_DIR  = os.path.expanduser("~/scratch/cn_project/run")
os.makedirs(OUT_DIR, exist_ok=True)

print("Starting to tune the control net!")
# From spatial decoder ipynb to use same class mappings & color schemes; establish color pallete
# define the color palette:

palette = np.asarray([
    [0, 0, 0],
    [120, 120, 120],
    [180, 120, 120],
    [6, 230, 230],
    [80, 50, 50],
    [4, 200, 3],
    [120, 120, 80],
    [140, 140, 140],
    [204, 5, 255],
    [230, 230, 230],
    [4, 250, 7],
    [224, 5, 255],
    [235, 255, 7],
    [150, 5, 61],
    [120, 120, 70],
    [8, 255, 51],
    [255, 6, 82],
    [143, 255, 140],
    [204, 255, 4],
    [255, 51, 7],
    [204, 70, 3],
    [0, 102, 200],
    [61, 230, 250],
    [255, 6, 51],
    [11, 102, 255],
    [255, 7, 71],
    [255, 9, 224],
    [9, 7, 230],
    [220, 220, 220],
    [255, 9, 92],
    [112, 9, 255],
    [8, 255, 214],
    [7, 255, 224],
    [255, 184, 6],
    [10, 255, 71],
    [255, 41, 10],
    [7, 255, 255],
    [224, 255, 8],
    [102, 8, 255],
    [255, 61, 6],
    [255, 194, 7],
    [255, 122, 8],
    [0, 255, 20],
    [255, 8, 41],
    [255, 5, 153],
    [6, 51, 255],
    [235, 12, 255],
    [160, 150, 20],
    [0, 163, 255],
    [140, 140, 140],
    [250, 10, 15],
    [20, 255, 0],
    [31, 255, 0],
    [255, 31, 0],
    [255, 224, 0],
    [153, 255, 0],
    [0, 0, 255],
    [255, 71, 0],
    [0, 235, 255],
    [0, 173, 255],
    [31, 0, 255],
    [11, 200, 200],
    [255, 82, 0],
    [0, 255, 245],
    [0, 61, 255],
    [0, 255, 112],
    [0, 255, 133],
    [255, 0, 0],
    [255, 163, 0],
    [255, 102, 0],
    [194, 255, 0],
    [0, 143, 255],
    [51, 255, 0],
    [0, 82, 255],
    [0, 255, 41],
    [0, 255, 173],
    [10, 0, 255],
    [173, 255, 0],
    [0, 255, 153],
    [255, 92, 0],
    [255, 0, 255],
    [255, 0, 245],
    [255, 0, 102],
    [255, 173, 0],
    [255, 0, 20],
    [255, 184, 184],
    [0, 31, 255],
    [0, 255, 61],
    [0, 71, 255],
    [255, 0, 204],
    [0, 255, 194],
    [0, 255, 82],
    [0, 10, 255],
    [0, 112, 255],
    [51, 0, 255],
    [0, 194, 255],
    [0, 122, 255],
    [0, 255, 163],
    [255, 153, 0],
    [0, 255, 10],
    [255, 112, 0],
    [143, 255, 0],
    [82, 0, 255],
    [163, 255, 0],
    [255, 235, 0],
    [8, 184, 170],
    [133, 0, 255],
    [0, 255, 92],
    [184, 0, 255],
    [255, 0, 31],
    [0, 184, 255],
    [0, 214, 255],
    [255, 0, 112],
    [92, 255, 0],
    [0, 224, 255],
    [112, 224, 255],
    [70, 184, 160],
    [163, 0, 255],
    [153, 0, 255],
    [71, 255, 0],
    [255, 0, 163],
    [255, 204, 0],
    [255, 0, 143],
    [0, 255, 235],
    [133, 255, 0],
    [255, 0, 235],
    [245, 0, 255],
    [255, 0, 122],
    [255, 245, 0],
    [10, 190, 212],
    [214, 255, 0],
    [0, 204, 255],
    [20, 0, 255],
    [255, 255, 0],
    [0, 153, 255],
    [0, 41, 255],
    [0, 255, 204],
    [41, 0, 255],
    [41, 255, 0],
    [173, 0, 255],
    [0, 245, 255],
    [71, 0, 255],
    [122, 0, 255],
    [0, 255, 184],
    [0, 92, 255],
    [184, 255, 0],
    [0, 133, 255],
    [255, 214, 0],
    [25, 194, 194],
    [102, 255, 0],
    [92, 0, 255],
])

# New colour palette for the 10 segmented categories
structure = [120, 120, 120]
sky = [6, 230, 230]
nature = [4, 200, 3]
water = [0, 102, 200]
ground = [120, 120, 8]
furniture = [140, 140, 140]
person = [235, 255, 7]
animal = [255, 0, 122]
vehicle = [204, 70, 3]
other = [0, 255, 173]

# Intialize the numpy array to 150
category_10_mapping = np.empty(150, dtype=np.int64)

new_colour_palette = []


# make indexable category arr
ten_cat = np.array([
    structure, #[120, 120, 120]
    sky, #[6, 230, 230]
    nature, # [4, 200, 3]
    water, # [0, 102, 200]
    ground, # [120, 120, 8]
    furniture, # [140, 140, 140]
    person, #[235, 255, 7]
    animal, # [255, 0, 122]
    vehicle, # [204, 70, 3]
    other, # [0, 255, 173]
], dtype=np.uint8)


def load_clip_target(clip_target_path):
    clip_target = torch.load(clip_target_path, map_location="cpu") 
    clip_target = F.normalize(clip_target.float(), p=2, dim=-1)
    return clip_target

#define device: 
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
device = torch.device(device)



# # Training ControlNet to Tune To 10-Class Mask

# Resources:
#  
#  https://github.com/huggingface/diffusers/blob/main/examples/controlnet/train_controlnet.py
#  https://huggingface.co/blog/train-your-controlnet
#  


from torchvision import transforms
class CombinedData(torch.utils.data.Dataset):
    def __init__(self, embedding, img_path, mask_path, embed_scale, rows, palette):
            self.embedding = torch.as_tensor(embedding).float()
            self.img_path = img_path  # "subj01_data/subj01_nsdgeneral.hdf5"
            self.mask_path = mask_path # "decoder_outputs/subj01_10_segmentation_masks.h5"
            self.palette = palette
            self.embed_scale = embed_scale
            self.rows = rows 

            self.f_img = None
            self.f_mask = None

            self.image_transforms = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            )

            self.mask_transform = transforms.ToTensor()

    def __len__(self):
        return len(self.rows)

    def _openfile(self):
        if self.f_img is None:
            self.f_img = h5py.File(self.img_path, "r")
        if self.f_mask is None:
            self.f_mask = h5py.File(self.mask_path, "r")

    def __getitem__(self, idx):
        sample = int(self.rows[idx])
        self._openfile()

        #get image from idx
        real_imgs = self.f_img["images"][sample].astype(np.uint8)
        real_imgs = Image.fromarray(real_imgs)
        real_imgs = real_imgs.resize((512,512), Image.Resampling.BILINEAR)

        #get masks from idx
        masks = self.f_mask["masks"][sample].astype(np.uint8)
        masks = self.palette[masks]
        masks = Image.fromarray(masks)
        masks = masks.resize((512,512), Image.Resampling.NEAREST)

        embedding = F.normalize(self.embedding[sample], dim=-1) * self.embed_scale
        embedding = embedding.view(1, 768)
        # transforms
        # https://github.com/huggingface/diffusers/blob/main/examples/controlnet/train_controlnet.py


        img = self.image_transforms(real_imgs)
        mask = self.mask_transform(masks)

        item = {"image":img,"masks":mask, "embedding":embedding}
        return item

    def close(self):
        if self.f_img is not None:
            self.f_img.close()
            self.f_img = None

        if self.f_mask is not None:
            self.f_mask.close()
            self.f_mask = None


# In[44]:


#mask_path = "decoder_outputs/subj01_10_segmentation_masks.h5"
#img_path = "subj01_data/subj01_nsdgeneral.hdf5"
#clip_target_path = "decoder_outputs/target_clip_embeds.pt"
mask_path=os.path.join(DATA_DIR,"subj01_10_segmentation_masks.h5")
img_path = os.path.join(DATA_DIR, "subj01_nsdgeneral.hdf5")
clip_target_path = os.path.join(DATA_DIR,"target_clip_embeds.pt")
embed_scale = embed_scale = 18.623279571533203

num_train_rows = 5000
train_rows = np.sort(np.random.default_rng(7643).choice(np.arange(0, 22200), size=num_train_rows, replace=False))


clip_target = load_clip_target(clip_target_path=clip_target_path)

dataset = CombinedData(
    embedding=clip_target,              
    img_path=img_path,            
    mask_path=mask_path,             
    embed_scale=embed_scale,            
    rows=train_rows,           
    palette=ten_cat,                    
)

num_val_rows = 50
val_rows = np.sort(np.random.default_rng(7643).choice(np.arange(22200, 24975), size=num_val_rows, replace=False))
valset = CombinedData(
    embedding=clip_target,              
    img_path=img_path,            
    mask_path=mask_path,             
    embed_scale=embed_scale,            
    rows=val_rows,           
    palette=ten_cat,                    
)

np.save(os.path.join(OUT_DIR,"train_rows.npy"),train_rows)
np.save(os.path.join(OUT_DIR,"val_rows.npy"),val_rows)
print(f"len dataset: {len(dataset)} ; len val set: {len(valset)}")    



# https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/controlnet/pipeline_controlnet.py
# https://huggingface.co/docs/diffusers/en/tutorials/basic_training
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UNet2DConditionModel, DDPMScheduler, AutoencoderKL, UNet2DConditionModel
import torch
from torch import optim

#init device to be used throughout
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
device = torch.device(device)


#init ControlNet & Stable Diffusion - Image Variation model
controlnet_train = ControlNetModel.from_pretrained("lllyasviel/sd-controlnet-seg", torch_dtype=torch.float32).to(device).train()
controlnet_train.enable_gradient_checkpointing()
noise_scheduler = DDPMScheduler.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="scheduler")


# Optimizer creation
optimizer_class = torch.optim.AdamW
params_to_optimize = controlnet_train.parameters()

learning_rate_arr = [1e-3, 1e-4, 1e-5]
learning_rate = learning_rate_arr[2]

optimizer = optimizer_class(
    params_to_optimize,
    lr=learning_rate,
    betas=(0.9, 0.999),
    weight_decay=0.01,
)


#pipe.unet.requires_grad_(False) #keep OG pipeline unet
#vae=pipe.vae.requires_grad_(False) #keep OG pipeline vae
vae=AutoencoderKL.from_pretrained("lambda/sd-image-variations-diffusers",subfolder="vae",torch_dtype=torch.float16).to(device).requires_grad_(False).eval()
unet =UNet2DConditionModel.from_pretrained("lambda/sd-image-variations-diffusers", subfolder="unet", torch_dtype=torch.float16).to(device).requires_grad_(False).eval()


print(noise_scheduler.config.prediction_type)


# Load data: :
from torch.utils.data import Subset, DataLoader
def load_data(dataset, n_samples = len(dataset), batch_size=1, shuffle=False):
    loader = DataLoader(
        Subset(dataset, range(n_samples)),
        batch_size=batch_size,
        shuffle=shuffle,
    )

    return loader



def encode_latents(images):
    with torch.no_grad():
        latents = images.to(device, dtype=torch.float16)
        latents = vae.encode(latents).latent_dist.sample() * vae.config.scaling_factor   
        latents = latents.float()
        return latents



# source for noise flow for training decoder 
# Intentionally kept similiar to original such that training as close to OG and modified ot fit my need

# https://github.com/huggingface/diffusers/blob/main/examples/controlnet/train_controlnet.py 

def diffusion_loss(latents, masks, embeddings, noise=None, timesteps=None):

    bsz = latents.shape[0]

    # Sample noise that we'll add to the latents
    if(noise is None):
        noise = torch.randn_like(latents)


    # Sample a random timestep for each image
    if timesteps is None:
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
        timesteps = timesteps.long()

    # Add noise to the latents according to the noise magnitude at each timestep
    # (this is the forward diffusion process)
    noisy_latents = noise_scheduler.add_noise(
        latents.float(),
        noise.float(),
        timesteps).to(device, dtype=torch.float32)

    down_block_res_samples, mid_block_res_sample = controlnet_train(
        noisy_latents,
        timesteps,
        controlnet_cond=masks.to(device, dtype=torch.float32),
        encoder_hidden_states=embeddings.to(device, dtype=torch.float32).view(bsz,1,768),
        return_dict=False,
    )

    # Predict the noise residual
    model_pred = unet(
        noisy_latents.to(device, dtype=torch.float16),
        timesteps,
        encoder_hidden_states=embeddings.to(device, dtype=torch.float16).view(bsz,1,768),
        down_block_additional_residuals=[
            sample.to(dtype=torch.float16) for sample in down_block_res_samples
        ],
        mid_block_additional_residual=mid_block_res_sample.to(dtype=torch.float16),
        return_dict=False,
    )[0]

    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
    return loss



# evaluation set
evals = []
g = torch.Generator().manual_seed(7643)
loader = load_data(valset, n_samples=len(valset), batch_size =1, shuffle=False)

for batch in loader:
    latents = encode_latents(batch["image"])
    noise = torch.randn(latents.shape, generator=g).to(device)
    timesteps = timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                        (latents.shape[0],), generator=g).to(device)
    

    evals.append({
        "latents":latents,
        "masks":batch["masks"],
        "embedding":batch["embedding"],
        "noise":noise,
        "timesteps":timesteps
    })



def evaluate(evals):

    with torch.no_grad():
        controlnet_train.eval()
        losses = []
        for item in evals:
            diff_loss = diffusion_loss(
                latents=item["latents"],
                masks=item["masks"],
                embeddings=item["embedding"],
                noise=item["noise"],
                timesteps=item["timesteps"]
            )

            losses.append(diff_loss.item())

        controlnet_train.train()

    return sum(losses) / len(losses)



# MAIN TRAINING LOOP HERE
loss_history = {"step":[],"loss":[], "gradient":[]}
eval_history = {"step":[],"eval_loss":[]}

global_steps = 0
eval_steps = 100
num_epochs = 1 #30 
batch_size=2
n_samples = len(dataset)



grad_accum = 1
scaler = torch.amp.GradScaler("cuda",enabled=(device.type=="cuda"))

loader = load_data(dataset, n_samples=n_samples, batch_size=batch_size, shuffle=True)

print(f"TuneNet Params: device {device} | n_samples {n_samples} | batch_size {batch_size} | "
      f"num_epochs {num_epochs} | eval_steps {eval_steps} | "
      f"lr {learning_rate} | "
      f"steps/epoch {len(loader)} | total steps {len(loader) * num_epochs}",
      flush=True)

evaluation =  evaluate(evals)
eval_history["step"].append(global_steps)
eval_history["eval_loss"].append(evaluation)
print(f"BASELINE: step {global_steps}  eval {evaluation:.4f}", flush=True)
best_eval = evaluation

t0 = time.time()
for i in range(num_epochs):
    
    controlnet_train.train()
    for step, batch in enumerate(loader):
        latents = encode_latents(batch["image"])
        optimizer.zero_grad()
        loss = diffusion_loss(latents = latents, masks=batch["masks"],embeddings=batch["embedding"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        #loss.backward()        
        grad = torch.nn.utils.clip_grad_norm_(controlnet_train.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        #optimizer.step()

        loss_history["step"].append(global_steps)
        loss_history["loss"].append(loss.item())
        loss_history["gradient"].append(grad.item())
        global_steps+=1

        #eval:
        if global_steps % eval_steps == 0:
            train_time = (time.time() - t0) / eval_steps #training time

            evaluation =  evaluate(evals)            
            eval_history["step"].append(global_steps)
            eval_history["eval_loss"].append(evaluation)
            
            if evaluation < best_eval: 
                best_eval=evaluation
                controlnet_train.save_pretrained(os.path.join(OUT_DIR,"best"))

            json.dump({"train": loss_history, "eval": eval_history}, open(os.path.join(OUT_DIR, "tune_history.json"), "w"))
            
            print(f"step {global_steps} | train {loss.item():.4f} | eval {evaluation:.4f} | gn {grad.item():.2f} | time {train_time}s/step", flush=True)
            t0 = time.time()

controlnet_train.save_pretrained(os.path.join(OUT_DIR, "final"))

