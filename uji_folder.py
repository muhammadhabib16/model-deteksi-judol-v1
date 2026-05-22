import os
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

def uji_massal_folder(path_folder):
    print(f"=== MEMULAI PENGUJIAN MASSAL DI FOLDER: {path_folder} ===")
    
    folder_model = "model bagus/model_judol_V3_sempurna"
    
    # 1. OPTIMASI: Memuat Model HANYA SATU KALI
    print("[1] Memuat model dari brankas lokal (Mohon tunggu)...")
    try:
        processor = AutoImageProcessor.from_pretrained(folder_model)
        model = AutoModelForImageClassification.from_pretrained(folder_model)
    except Exception as e:
        print(f"GAGAL MEMUAT MODEL: {e}")
        return

    # 2. Mencari semua file gambar di dalam folder
    ekstensi_valid = ('.png', '.jpg', '.jpeg', '.webp')
    daftar_file = [f for f in os.listdir(path_folder) if f.lower().endswith(ekstensi_valid)]
    
    if not daftar_file:
        print("GAGAL: Tidak ada file gambar (.png, .jpg, .jpeg, .webp) di folder tersebut!")
        return
    
    print(f"[2] Ditemukan {len(daftar_file)} gambar. Memulai deteksi...\n")
    print("-" * 60)
    print(f"{'NAMA FILE':<30} | {'PREDIKSI':<12} | {'AKURASI'}")
    print("-" * 60)

    # 3. Looping: Menguji gambar satu per satu
    for nama_file in daftar_file:
        path_lengkap = os.path.join(path_folder, nama_file)
        
        try:
            gambar_asli = Image.open(path_lengkap).convert("RGB")
        except Exception:
            print(f"{nama_file[:28]:<30} | ERROR BACA GAMBAR")
            continue

        # Proses transformasi
        inputs = processor(images=gambar_asli, return_tensors="pt")
        
        # Proses Inferensi (Menebak)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            
        # Kalkulasi probabilitas
        probabilitas = F.softmax(logits, dim=1)
        id_prediksi = logits.argmax(-1).item()
        persentase_yakin = probabilitas[0][id_prediksi].item() * 100
        #label_hasil = model.config.id2label[str(id_prediksi)]
        
        # Mengambil label dengan penanganan tipe data ganda (Int dan String)
        label_hasil = model.config.id2label.get(id_prediksi, model.config.id2label.get(str(id_prediksi), "TIDAK DIKENAL"))
        # Cetak hasil sebaris agar rapi seperti tabel
        print(f"{nama_file[:28]:<30} | {label_hasil[:10].upper():<12} | {persentase_yakin:.2f}%")

    print("-" * 60)
    print("=== PENGUJIAN MASSAL SELESAI ===")

# --- CARA PENGGUNAAN ---
if __name__ == '__main__':
    # 1. Buat folder baru bernama 'gambar_uji' di dalam proyek Bos.
    # 2. Masukkan puluhan gambar tes ke dalam folder tersebut.
    # 3. Jalankan script ini.
    nama_folder_target = "gambar_uji" 
    
    if os.path.exists(nama_folder_target):
        uji_massal_folder(nama_folder_target)
    else:
        print(f"BOS! Folder '{nama_folder_target}' belum dibuat. Bikin dulu foldernya dan isi gambar!")