import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import time
from tqdm import tqdm

# ==========================================
# KONFIGURASI GLOBAL
# ==========================================
TRAIN_DIR = 'train'
TEST_DIR = 'test'

# Parameter Training
BATCH_SIZE = 64
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2 

EMOTION_NAMES = {
    '1': 'Surprise', '2': 'Fear', '3': 'Disgust', '4': 'Happiness',
    '5': 'Sadness', '6': 'Anger', '7': 'Neutral'
}

def main():
    # 1. DEVICE CONFIGURATION
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ MENGGUNAKAN APPLE SILICON GPU (MPS) - M4 PRO MODE ON!")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("✅ Menggunakan Nvidia CUDA")
    else:
        device = torch.device("cpu")
        print("⚠️ Menggunakan CPU")

    # 2. PERSIAPAN DATA
    print("\n[1/4] Mempersiapkan Dataset...")

    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        'train': datasets.ImageFolder(TRAIN_DIR, data_transforms['train']),
        'test': datasets.ImageFolder(TEST_DIR, data_transforms['test'])
    }

    folder_names = image_datasets['train'].classes
    class_names_display = [EMOTION_NAMES.get(x, x) for x in folder_names]
    NUM_CLASSES = len(folder_names)
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}

    print(f"Kelas Terdeteksi: {folder_names} -> Mapped: {class_names_display}")
    print(f"Total Gambar: Train={dataset_sizes['train']}, Test={dataset_sizes['test']}")

    # Handling Imbalance
    class_counts = np.bincount(image_datasets['train'].targets)
    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float)
    sample_weights = [class_weights[label] for label in image_datasets['train'].targets]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    class_weights_tensor = (class_weights / class_weights.sum() * NUM_CLASSES).to(device)

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, sampler=sampler, num_workers=2),
        'test': DataLoader(image_datasets['test'], batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    }

    # 3. DEFINISI MODEL (RESNET-50)
    print("\n[2/4] Membangun Model ResNet-50...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # 4. TRAINING LOOP
    print(f"\n[3/4] Mulai Training ({NUM_EPOCHS} Epochs)...")
    
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            
            loop = tqdm(dataloaders[phase], leave=False)
            for inputs, labels in loop:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                loop.set_description(f"{phase} Epoch {epoch+1}")
                loop.set_postfix(loss=loss.item())

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            # --- PERBAIKAN DI SINI: Ganti .double() jadi .float() ---
            epoch_acc = running_corrects.float() / dataset_sizes[phase] 

            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), 'best_resnet_model_local.pth')

    time_elapsed = time.time() - start_time
    print(f'\nPelatihan Selesai dalam {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best Val Acc: {best_acc:.4f}')

    # 5. EVALUASI
    print("\n[4/4] Evaluasi Akhir...")
    model.load_state_dict(torch.load('best_resnet_model_local.pth', weights_only=True))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloaders['test']):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n--- CLASSIFICATION REPORT (ResNet-50) ---")
    print(classification_report(all_labels, all_preds, target_names=class_names_display, digits=4))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names_display, yticklabels=class_names_display)
    plt.title('Confusion Matrix - ResNet-50 (Retrained)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix_resnet_local.png')
    print("Gambar Confusion Matrix tersimpan sbg 'confusion_matrix_resnet_local.png'")

if __name__ == '__main__':
    main()