import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFont
import os
import json
from Model import EncoderDecoder
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

torch.multiprocessing.set_sharing_strategy('file_system')

def gaussian(xL, yL, H, W, sigma=5):
    x = np.arange(0, W, 1, float)
    y = np.arange(0, H, 1, float)
    x, y = np.meshgrid(x, y) 
    dist_sq = (x - xL)**2 + (y - yL)**2
    channel = np.exp(-dist_sq / (2 * sigma**2))
    return channel.astype(np.float32)


def make_oneshot_prediction(model, device, transform, epoch, save_path="oneshot_debug"):
    model.eval()
    if not os.path.exists(save_path): os.makedirs(save_path)
    img_door2_path = "../test-task/val/camera_door2_2025-11-27_15-08-08/door2/frame_000091.jpg"
    img_src_path = "../test-task/val/camera_door2_2025-11-27_15-08-08/top/frame_000091.jpg"
    target_x = 606.212664185355
    target_y = 	443.661451266685

    source_x, source_y = 1967.565961198421, 121.31014295129812
    
    resolution = 1024
    res = resolution // 2

    def get_crop(path, x, y):
        img = Image.open(path).convert('RGB')
        w, h = img.size
        
        shift_x = np.random.randint(-256, 256)
        shift_y = np.random.randint(-256, 256)

        cx = x+shift_x
        cy = y+shift_y

        l = int(cx - res)
        u = int(cy - res)

        if l < 0: l = 0
        if u < 0: u = 0
        if l + resolution > w: l = w - resolution
        if u + resolution > h: u = h - resolution
        cropped = img.crop((l, u, l + resolution, u + resolution))

        return cropped, (x - l)/resolution, (y - u)/resolution, l, u
    img_door2, tx_norm, ty_norm, real_l, real_u = get_crop(img_door2_path, target_x, target_y)
    img_src, sx_norm, sy_norm, _ , _ = get_crop(img_src_path, source_x, source_y)

    h_size = 448
    print(f"DEBUG NORM COORDS: {sx_norm}, {sy_norm}")
    target_heatmap = gaussian(tx_norm * h_size, ty_norm * h_size, h_size, h_size, sigma=3)
    source_heatmap = gaussian(sx_norm * h_size, sy_norm * h_size, h_size, h_size, sigma=3)
    target_heatmap = torch.from_numpy(target_heatmap).unsqueeze(0)
    source_heatmap = torch.from_numpy(source_heatmap).unsqueeze(0)
    target_heatmap = target_heatmap * 20.0
    source_heatmap = source_heatmap * 20.0

    img_door2 = transform(img_door2)
    img_src = transform(img_src)
        
    img_src_with_point = torch.cat([img_src, source_heatmap], dim=0) 

    input_tensor = torch.cat([img_door2, img_src_with_point], dim=0)
    
    input_tensor = input_tensor.unsqueeze(0)

    with torch.no_grad():
        input_tensor = input_tensor.to(device)

        print(f"DEBUG INPUT SHAPE: {input_tensor.shape}")
        print(f"DEBUG HEATMAP SUM: {source_heatmap.sum().item()}")
    
        output_heatmap = model(input_tensor)
        pred_coords_norm = SoftArgMax(output_heatmap, tau=0.1) # (1, 2)
    
    print(f"coords vector: {pred_coords_norm}")
    coords = pred_coords_norm.flatten()
    pred_x_crop = coords[0].item() * resolution
    pred_y_crop = coords[1].item() * resolution

    full_pred_x = pred_x_crop + real_l
    full_pred_y = pred_y_crop + real_u
    full_img = Image.open(img_door2_path).convert('RGB')
    full_img_bw = full_img.convert('L').convert('RGB')
    draw = ImageDraw.Draw(full_img_bw)
    r = 15
    draw.ellipse((target_x - r, target_y - r, target_x + r, target_y + r), outline="green", width=5)

    draw.line((full_pred_x - r, full_pred_y - r, full_pred_x + r, full_pred_y + r), fill="red", width=3)
    draw.line((full_pred_x + r, full_pred_y - r, full_pred_x - r, full_pred_y + r), fill="red", width=3)

    full_img_bw.save(f"{save_path}/epoch_{epoch:03d}.png")
    model.train()



class PreprocessDataImage(Dataset):
    def __init__(self, root_dir, session_list, source_type='top', transform=None):
        self.root_dir = root_dir
        self.samples = []
        self.transform = transform
        for session in session_list:
            path = os.path.join(root_dir, session, f"coords_{source_type}.json")
            if not os.path.exists(path): continue
            with open(path, 'r') as f:
                pairs = json.load(f)
            for pair in pairs:
                f1 = os.path.join(root_dir, session, *pair['file1_path'].split('/')[-2:])
                f2 = os.path.join(root_dir, session, *pair['file2_path'].split('/')[-2:])
                
                d2_coords = {p['number']: (p['x'], p['y']) for p in pair['image1_coordinates']}
                src_coords = {p['number']: (p['x'], p['y']) for p in pair['image2_coordinates']}
                for num in d2_coords:
                    if num in src_coords:
                        self.samples.append({
                            'img_door2': f1,
                            'img_src': f2,
                            'x_src': src_coords[num][0], 'y_src': src_coords[num][1],
                            'target_x': d2_coords[num][0], 'target_y': d2_coords[num][1]
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        img_door2 = Image.open(s['img_door2']).convert('RGB')
        img_src = Image.open(s['img_src']).convert('RGB')

        resolution = 1024
        res = resolution // 2

        def get_crop_data(img, x, y):
            w, h = img.size

            shift_x = np.random.randint(-256, 256)
            shift_y = np.random.randint(-256, 256)

            cx = x+shift_x
            cy = y+shift_y

            l = int(cx - res)
            u = int(cy - res)


            if l < 0: l = 0
            if u < 0: u = 0
            if l + resolution > w: l = w - resolution
            if u + resolution > h: u = h - resolution
            cropped = img.crop((l, u, l + resolution, u + resolution))
            return cropped, (x - l) / resolution, (y - u) / resolution

        img_door2, tx_norm, ty_norm = get_crop_data(img_door2, s['target_x'], s['target_y'])
        img_src, sx_norm, sy_norm = get_crop_data(img_src, s['x_src'], s['y_src'])

        h_size = 448
        target_heatmap = gaussian(tx_norm * h_size, ty_norm * h_size, h_size, h_size, sigma=3)
        source_heatmap = gaussian(sx_norm * h_size, sy_norm * h_size, h_size, h_size, sigma=3)

        target_heatmap = torch.from_numpy(target_heatmap).unsqueeze(0)
        source_heatmap = torch.from_numpy(source_heatmap).unsqueeze(0)

        source_heatmap = source_heatmap * 20.0
        target_heatmap = target_heatmap * 20.0

        #source_heatmap = torch.zeros_like(source_heatmap)

        if self.transform:
            img_door2 = self.transform(img_door2)
            img_src = self.transform(img_src)

        img_src_with_point = torch.cat([img_src, source_heatmap], dim=0)

        return img_door2, img_src_with_point, target_heatmap


def weighted_mse_loss(pred, target, weight=500):
    weights = torch.ones_like(target) + (target * weight)
    loss = (pred - target)**2
    return (loss * weights).mean()

def coordinate_loss(pred_hm, target_hm):
    loss_hm = torch.nn.functional.mse_loss(pred_hm, target_hm)

    pred_coords = SoftArgMax(pred_hm, tau=0.1)
    with torch.no_grad():
        target_coords = SoftArgMax(target_hm, tau=0.1)
    loss_coord = torch.nn.functional.mse_loss(pred_coords, target_coords)
    
    return loss_hm + 10.0 * loss_coord

def SoftArgMax(heatmap, tau = 1.0):
    B, C, H, W = heatmap.shape
    flat = heatmap.view(B, C, -1)
    flat = flat/tau
    probs = torch.softmax(flat, dim=-1)

    device = heatmap.device

    x_grid = torch.linspace(0,1,W,device=device)
    y_grid = torch.linspace(0,1,H,device=device)
    y_grid, x_grid = torch.meshgrid(y_grid,x_grid, indexing='ij')

    x_grid = x_grid.reshape(-1)
    y_grid = y_grid.reshape(-1)

    x_hm = torch.sum(probs*x_grid, dim=-1)
    y_hm = torch.sum(probs*y_grid, dim=-1)

    return  torch.stack([x_hm, y_hm], dim=-1)
    


def get_coords_from_heatmap(heatmap):
    B, C, H, W = heatmap.shape
    flat = heatmap.view(B, -1)
    max_idx = torch.argmax(flat, dim=1)
    preds_y = (max_idx // W).float() / H
    preds_x = (max_idx % W).float() / W
    return torch.stack([preds_x, preds_y], dim=1)


def train_epoch(model, optimizer, scheduler, criterion, dataloader, device):
    model.train()
    running_loss = 0.0
    for img1, img2_p, target_h in tqdm(dataloader, desc="Train"):
        inputs = torch.cat([img1, img2_p], dim=1).to(device)
        target_h = target_h.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, target_h)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
    return running_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    total_med = 0.0
    res = 1024
    with torch.no_grad():
        for img1, img2_p, target_h in dataloader:
            inputs = torch.cat([img1, img2_p], dim=1).to(device)
            outputs = model(inputs)

            p_coords = SoftArgMax( outputs, tau=0.1 )
            t_coords = SoftArgMax(target_h.to(device), tau= 0.1)
            
            dist = torch.sqrt(torch.sum(((p_coords - t_coords) * res)**2, dim=1) + 1e-8)
            total_med += dist.mean().item()
    return total_med / len(dataloader)

def warmup_batchnorm(model, dataloader, device, num_batches=10):
    model.train()

    with torch.no_grad():
        for i, (img1, img2_p, _) in enumerate(dataloader):
            if i >= num_batches:
                break

            inputs = torch.cat([img1, img2_p], dim=1).to(device)
            _ = model(inputs)

    model.eval()

transform = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def main():
    log_dir = f"runs/experiment_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    writer = SummaryWriter(log_dir)
    print(f"Записываю логи в: {log_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_root = "../test-task/train"
    val_root = "../test-task/val"
    

    train_ds_top = PreprocessDataImage(train_root, os.listdir(train_root), source_type='top', transform=transform)
    train_ds_bottom = PreprocessDataImage(train_root, os.listdir(train_root), source_type='bottom', transform=transform)

    val_ds_top = PreprocessDataImage(val_root, os.listdir(val_root), source_type='top', transform=transform)
    val_ds_bottom = PreprocessDataImage(val_root, os.listdir(val_root), source_type='bottom', transform=transform)

    train_ds = torch.utils.data.ConcatDataset([train_ds_top, train_ds_bottom])
    val_ds = torch.utils.data.ConcatDataset([val_ds_top, val_ds_bottom])
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)
    print(f"validate loader lenght: {len(val_loader)} and traind loader lenght: {len(train_loader)}")
    model = EncoderDecoder(in_channels=7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = coordinate_loss
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
                    optimizer, 
                    max_lr=1e-3,
                    steps_per_epoch=len(train_loader), 
                    epochs=50
                )

    best_med = float('inf')
    for epoch in range(50):
        t_loss = train_epoch(model, optimizer, scheduler,criterion, train_loader, device)
        v_med = evaluate(model, val_loader, device)
        writer.add_scalar('Loss/train', t_loss, epoch)
        writer.add_scalar('Val MED', v_med, epoch)
        writer.flush()


        if v_med < best_med:
            best_med = v_med
            torch.save(model.state_dict(), os.path.join(log_dir, 'model.pth'))
        print(f"Epoch {epoch} | Loss: {t_loss:.6f} | Val MED: {v_med:.2f} px")
        if epoch%5 == 0:
            warmup_batchnorm(model, val_loader, device, epoch)
            make_oneshot_prediction(model, device, transform, epoch)
    warmup_batchnorm(model, val_loader, device, epoch)
    make_oneshot_prediction(model, device, transform, epoch)
if __name__ == '__main__':
    main()