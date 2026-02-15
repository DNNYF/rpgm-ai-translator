# RPG Maker Universal Translator 🕹️

🎮 Aplikasi GUI untuk menerjemahkan game RPG Maker XP, VX, VX Ace, MV, dan MZ secara otomatis.

👊 Kamu fokus bikin game, biar AI bantu urusan translasi.

| Original language 🇮🇹 | Automatic Translation 🇺🇸 |
|:----------------------:|:-------------------------:|
|  ![](images/ita2.jpg)  |     ![](images/en2.jpg)   |
|  ![](images/ita1.jpg)  |     ![](images/en1.jpg)   |

## Fitur Utama ✨

- Deteksi otomatis versi RPG Maker (XP/VX/VX Ace/MV/MZ)
- GUI modern dengan alur kerja 8 langkah
- Drag-and-drop folder game
- Statistik progres dan panel review teks
- Translation memory dan glossary
- Ekspor/Impor JSON, CSV, XLSX, PO
- Backup otomatis dan rollback

## Dukungan File 🎮

- MV/MZ: JSON (`data/*.json`)
- XP/VX/VX Ace: `.rxdata`, `.rvdata`, `.rvdata2`
- Map files dan CommonEvents terdeteksi otomatis

## Quick Start (GUI) ⚡

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Jalankan GUI:
   ```
   python universal_gui.py
   ```
   atau double‑click `run_gui.bat`.
3. Ikuti step 1–8 di sidebar.

## Workflow 8 Langkah 🧭

1. Folder Selection
2. Provider Configuration
3. File Selection
4. Translation Options
5. Batch Processing
6. Review and Edit
7. Export / Import
8. Game Integration

## Provider yang Didukung 🤖

- Ollama (local LLM)
- OpenRouter
- DeepL
- Google Translate API
- Azure Translator
- Custom endpoint

## Dokumentasi Ollama (Local LLM) 🦙

### 1) Instalasi Ollama

Unduh dan install dari: https://ollama.com/download

### 2) Jalankan Ollama

Pastikan service berjalan di port default `11434`.

### 3) Unduh model

Contoh:
```
ollama pull llama3
```

### 4) Konfigurasi di aplikasi

Di Step 2 (Provider Configuration):

- Provider: `Ollama`
- Model: `llama3` (atau model lain yang sudah di‑pull)
- Endpoint: `http://localhost:11434`

Klik **Apply Provider Settings**, lalu lanjutkan proses di Step 3–8.

## Catatan Dependency (Opsional) 🧩

- `rubymarshal` diperlukan untuk membaca file XP/VX/VX Ace
- `openpyxl` untuk ekspor/import XLSX
- `polib` untuk ekspor/import PO

Semua sudah termasuk di `requirements.txt`.

## CLI Legacy (Opsional) 🧪

Tool lama masih tersedia:

```
python dialogs_translator.py --print_neatly --source_lang it --dest_lang en
python objects_translator.py --source_lang it --dest_lang en
```
