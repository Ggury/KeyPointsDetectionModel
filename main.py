import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.feature_extraction import create_feature_extractor
import torchvision
from torchvision import transforms
from sklearn.decomposition import PCA
from PIL import Image
import os
import json
import joblib
from tqdm import tqdm

torch.multiprocessing.set_sharing_strategy('file_system')
cache_files = {
        'x_train': 'x_train.npy',
        'y_train': 'y_train.npy',
        'x_val': 'x_val.npy',
        'y_val': 'y_val.npy'
    }

def prepare_data(dataloader, resnet_extractor, PCA_model=None):
    resnet_extractor.eval()
    X_list = []
    Y_list = []
    coords = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet_extractor.to(device)
    with torch.no_grad():
        for img1, img2, c_src, tgt_c in tqdm(dataloader):
            out1 = resnet_extractor(img1.to(device))
            out2 = resnet_extractor(img2.to(device))

            f1 = out1['features'].flatten(1).cpu().numpy() #.reshape(img1.size(0), -1)
            f2 = out2['features'].flatten(1).cpu().numpy() #.reshape(img2.size(0), -1)

            # f1resnet = resnet_extractor(img1.to(device)).flatten(1).cpu().numpy()
            # f2resnet = resnet_extractor(img2.to(device)).flatten(1).cpu().numpy()
            if PCA_model == None:
                f1_pca = f1
                f2_pca = f2
            else:
                f1_pca = PCA_model.transform(f1)
                f2_pca = PCA_model.transform(f2)

            # features_img1.append(f1pca)
            # features_img2.append(f2pca)
            # c_src_np = c_src.numpy() if torch.is_tensor(c_src) else np.array(c_src)
            # c_src_np = c_src.numpy() if torch.is_tensor(c_src) else np.array(c_src)
            # src_c_np = src_c.numpy()
            
            # Объединяем: [координаты_входа, признаки1, признаки2]
            diff = f1 - f2
            combined_x = np.hstack([c_src, f1_pca, f2_pca, diff])
            X_list.append(combined_x)
            Y_list.append(tgt_c.numpy())
    return np.vstack(X_list), np.vstack(Y_list)
    #         coords.append(c_np.reshape(img1.size(0), -1))
    # X = np.hstack([np.vstack(coords), np.vstack(features_img1), np.vstack(features_img2)])
    # return X

class PreprocessDataImage(Dataset):
    def __init__(self, root_dir, session_list, source_type = 'top', transform = None):
        self.root_dir = root_dir
        self.samples = []
        self.transform = transform
        for session in session_list:
            path = os.path.join(root_dir, session, f"coords_{source_type}.json")
            if not os.path.exists(path): continue
            with open(path,'r') as f:
                pairs = json.load(f)
            for pair in pairs:
                f1 = os.path.join(root_dir, session, *pair['file1_path'].split('/')[-2:])
                f2 = os.path.join(root_dir, session, *pair['file2_path'].split('/')[-2:])

                d2_coords = {p['number']: (p['x'], p['y']) for p in pair['image1_coordinates']}
                src_coords = {p['number']: (p['x'], p['y']) for p in pair['image2_coordinates']}
                for num in d2_coords:
                    if num in src_coords:
                        self.samples.append(
                            {'img_door2': f1,
                            'img_src': f2,
                            'x_src': src_coords[num][0],
                            'y_src':src_coords[num][1],
                            'target_x':d2_coords[num][0],
                            'target_y':d2_coords[num][1]
                            })
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        s = self.samples[index]
        img_door2 = Image.open(s['img_door2']).convert('RGB')
        img_door2_w , img_door2_h = img_door2.size
        img_src = Image.open(s['img_src']).convert('RGB')
        img_src_w, img_src_h = img_src.size
        src_coords = torch.tensor([s['x_src'], s['y_src']], dtype= torch.float32)
        x_src, y_src = src_coords.tolist()
        x_src = src_coords[0].item()
        y_src = src_coords[1].item()
        target_coords = torch.tensor([s['target_x'], s['target_y']], dtype= torch.float32)
        x_tgt, y_tgt = target_coords.tolist()
        x_tgt = target_coords[0].item()
        y_tgt = target_coords[1].item()
        
        resolution = 1024
        res = resolution/2

        l_src, r_src = max(0, x_src-res), min(img_src_w, x_src+res)
        u_src, d_src = max(0, y_src-res), min(img_src_h, y_src+res)
        l_tgt, r_tgt = max(0, x_tgt-res), min(img_door2_w, x_tgt+res)
        u_tgt, d_tgt = max(0, y_tgt-res), min(img_door2_h, y_tgt+res)

        img_door2 = img_door2.crop((l_tgt, u_tgt, r_tgt, d_tgt))
        img_src = img_src.crop((l_src, u_src, r_src, d_src))

        src_x_local = (x_src - l_src) / resolution
        src_y_local = (y_src - u_src) / resolution
        
        tgt_x_local = (x_tgt - l_tgt) / resolution
        tgt_y_local = (y_tgt - u_tgt) / resolution

        src_coords_norm = torch.tensor([src_x_local, src_y_local], dtype=torch.float32)
        target_coords_norm = torch.tensor([tgt_x_local, tgt_y_local], dtype=torch.float32)

        if self.transform:
            img_door2 = self.transform(img_door2)
            img_src = self.transform(img_src)

        return img_door2, img_src, src_coords_norm, target_coords_norm

def MED_Loss(y_pred, y_true):
    return torch.mean(torch.sqrt(torch.sum((y_pred-y_true)**2, dim=1) + 1e-8))

def train_epoch(model, optimizer, dataloader, device):
    model.to(device)
    model.train()
    running_loss = 0.0
    for data, target in tqdm(dataloader, desc= "Train"):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        predict = model(data)
        loss = MED_Loss(predict,target)
        loss.backward()
        optimizer.step()
        running_loss+= loss.item()
    return running_loss / len(dataloader) 

def evaluate(model, dataloader, device):
    model.eval()
    total_med_pixels = 0.0
    resolution = 1024
    with torch.no_grad():
        for data, target in dataloader:
            data,target = data.to(device), target.to(device)
            predict = model(data)
            #batch_med = torch.sqrt(torch.sum((predict-target)**2)+ 1e-8)
            diff = (predict - target) * resolution 
            pixel_dist = torch.sqrt(torch.sum(diff**2, dim=1) + 1e-8)
            
            total_med_pixels += pixel_dist.mean().item()
    return total_med_pixels/len(dataloader)

class KeyPointsDataset(Dataset):

    def __init__(self, x_data, y_labels):
        self.x = torch.tensor(x_data, dtype=torch.float32)
        self.y = torch.tensor(y_labels, dtype=torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class KeyPointsModel(nn.Module):
    def __init__(self, dropout = 0.15, input_dim = 1026):
        super().__init__()
        self.dropout = dropout
        self.input_dim = input_dim
        self.MLP = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(self.dropout),

            nn.Linear(1024,512),
            nn.ReLU(),
            # nn.Dropout(self.dropout),
            
            nn.Linear(512, 256),
            nn.ReLU(),
            # nn.Dropout(self.dropout),

            nn.Linear(256,128),
            nn.ReLU(),
            # nn.Dropout(self.dropout),

            nn.Linear(128, 2),
        )
    def forward(self, x):
        return self.MLP(x)
    

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def main():
    resnet = torchvision.models.resnet34(weights='DEFAULT')
    resnet_extractor = create_feature_extractor(resnet, return_nodes={'layer4': 'features'})
    pca_model = joblib.load("pca_model_64.pkl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 32
    
    num_epochs = 50
    train_root_dir = "./test-task/train"
    train_sessions =  [d for d in os.listdir(train_root_dir) if os.path.isdir(os.path.join(train_root_dir, d))]
    train_ds = PreprocessDataImage(train_root_dir, train_sessions, transform= transform)
    


    val_root_dir = "./test-task/val"
    val_sessions = [d for d in os.listdir(val_root_dir) if os.path.isdir(os.path.join(val_root_dir, d))]
    val_ds = PreprocessDataImage(val_root_dir, val_sessions, transform= transform)
    
    temp_train_loader = DataLoader(dataset=train_ds, batch_size= batch_size, shuffle=True, num_workers=4)
    temp_val_loader =  DataLoader(dataset=val_ds, batch_size= batch_size, shuffle=True, num_workers=4)
    
    exist = all(os.path.exists(f) for f in cache_files.values())
    if exist:
        x_train_np = np.load(cache_files['x_train'])
        y_train_np = np.load(cache_files['y_train'])
        x_val_np = np.load(cache_files['x_val'])
        y_val_np = np.load(cache_files['y_val'])
    else:
        x_train_np, y_train_np = prepare_data(resnet_extractor=resnet_extractor,dataloader=temp_train_loader)
        x_val_np, y_val_np = prepare_data(resnet_extractor=resnet_extractor, dataloader= temp_val_loader)
        np.save('x_train.npy', x_train_np)
        np.save('y_train.npy', y_train_np)
        np.save('x_val.npy', x_val_np)
        np.save('y_val.npy', y_val_np)



    train_ds_r = KeyPointsDataset(x_train_np, y_train_np)
    val_ds_r = KeyPointsDataset(x_val_np, y_val_np)

    train_loader = DataLoader(dataset=train_ds_r, batch_size= batch_size, shuffle=True, num_workers=4)
    val_loader =  DataLoader(dataset=val_ds_r, batch_size= batch_size, shuffle=True, num_workers=4)
    model = KeyPointsModel(dropout=0.2, input_dim=x_train_np.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr = 4e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    for epoch in range(num_epochs):
        train_loss = train_epoch(model=model, optimizer=optimizer,dataloader= train_loader,device=device )
        val_metric = evaluate(model=model,dataloader=val_loader, device=device)
        print(f"Epoch:{epoch}. Validation loss: {val_metric}, train loss : {train_loss}")
        scheduler.step(val_metric)
    
if __name__=='__main__':
    main()