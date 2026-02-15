# RPG Maker Universal Translator

A GUI application to automatically translate RPG Maker XP, VX, VX Ace, MV, and MZ games.

Focus on making your game and let AI handle translation.

| Original language | Automatic Translation |
|:-----------------:|:---------------------:|
|  ![](images/ita2.jpg)  |  ![](images/en2.jpg) |
|  ![](images/ita1.jpg)  |  ![](images/en1.jpg) |

## Key Features

- Automatic RPG Maker version detection (XP/VX/VX Ace/MV/MZ)
- Modern GUI with an 8-step workflow
- Drag-and-drop game folder support
- Progress statistics and review panel
- Translation memory and glossary
- Export/Import JSON, CSV, XLSX, PO
- Automatic backup and rollback

## File Support

- MV/MZ: JSON (`data/*.json`)
- XP/VX/VX Ace: `.rxdata`, `.rvdata`, `.rvdata2`
- Map files and CommonEvents auto-detected

## Quick Start (GUI)

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Run the GUI:
   ```
   python universal_gui.py
   ```
   or double-click `run_gui.bat`.
3. Follow steps 1–8 in the sidebar.

## 8-Step Workflow

1. Folder Selection
2. Provider Configuration
3. File Selection
4. Translation Options
5. Batch Processing
6. Review and Edit
7. Export / Import
8. Game Integration

## Supported Providers

- Ollama (local LLM)
- OpenRouter
- DeepL
- Google Translate API
- Azure Translator
- Custom endpoint

## Ollama (Local LLM) Setup

### 1) Install Ollama

Download and install: https://ollama.com/download

### 2) Run Ollama

Make sure the service is running on the default port `11434`.

### 3) Pull a model

Example:
```
ollama pull llama3
```

### 4) Configure in the app

In Step 2 (Provider Configuration):

- Provider: `Ollama`
- Model: `llama3` (or any model you have pulled)
- Endpoint: `http://localhost:11434`

Click **Apply Provider Settings**, then continue with Steps 3–8.

## Dependency Notes (Optional)

- `rubymarshal` is required to read XP/VX/VX Ace files
- `openpyxl` for XLSX export/import
- `polib` for PO export/import

All are included in `requirements.txt`.

## Legacy CLI (Optional)

The older tools are still available:

```
python dialogs_translator.py --print_neatly --source_lang it --dest_lang en
python objects_translator.py --source_lang it --dest_lang en
```


forked from : davide97l/rpgmaker-mv-translator