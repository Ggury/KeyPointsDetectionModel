import torch
import os
from torch.utils.data import DataLoader
from torchvision import transforms
from Model import EncoderDecoder
# Импортируем твои функции и классы из основного файла (укажи правильное имя файла вместо train_script)
from main import PreprocessDataImage, evaluate, transform 

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Путь к весам и данным
    model_path = "model.pth" # Укажи актуальный путь к весам
    val_root = "./test-task/val"
    
    # 2. Инициализация модели
    model = EncoderDecoder(in_channels=7).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ Веса загружены из {model_path}")
    else:
        print(f"❌ Файл весов {model_path} не найден!")
        return

    # 3. Подготовка раздельных датасетов
    val_sessions = os.listdir(val_root)
    
    ds_top = PreprocessDataImage(val_root, val_sessions, source_type='top', transform=transform)
    ds_bottom = PreprocessDataImage(val_root, val_sessions, source_type='bottom', transform=transform)
    
    loader_top = DataLoader(ds_top, batch_size=32, shuffle=False, num_workers=4)
    loader_bottom = DataLoader(ds_bottom, batch_size=32, shuffle=False, num_workers=4)

    # 4. Расчет метрик
    print("Запуск валидации для Top камеры...")
    med_top = evaluate(model, loader_top, device)
    
    print("Запуск валидации для Bottom камеры...")
    med_bottom = evaluate(model, loader_bottom, device)

    # 5. Сохранение в тот самый "отдельный файл"
    results_text = (
        f"Final Validation Metrics (Mean Euclidean Distance):\n"
        f"--------------------------------------------------\n"
        f"Top to Door2:    {med_top:.2f} px\n"
        f"Bottom to Door2: {med_bottom:.2f} px\n"
        f"Average MED:     {(med_top + med_bottom) / 2:.2f} px\n"
    )
    
    with open("validation_results.txt", "w") as f:
        f.write(results_text)
    
    print("\n--- ИТОГ ---")
    print(results_text)
    print("Результаты сохранены в validation_results.txt")

if __name__ == '__main__':
    main()