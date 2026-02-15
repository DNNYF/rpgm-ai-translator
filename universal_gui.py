import csv
import datetime as dt
import json
import os
import queue
import re
import shutil
import sqlite3
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from fnmatch import fnmatch
from dataclasses import dataclass, field

from PySide6 import QtCore, QtGui, QtWidgets

try:
    import rubymarshal
except Exception:
    rubymarshal = None


@dataclass
class TranslationUnit:
    unit_id: str
    file_path: str
    key_path: str
    original: str
    translated: str = ""
    status: str = "pending"
    context: str = ""


@dataclass
class ProjectInfo:
    root_path: str
    version: str
    data_path: str
    files: list[str] = field(default_factory=list)
    units: list[TranslationUnit] = field(default_factory=list)


class TranslationMemory:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._initialized = False

    def ensure_db(self):
        if self._initialized:
            return
        self._init_db()
        self._initialized = True

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "create table if not exists translations (source text, target text, src_lang text, dst_lang text, context text, primary key(source, src_lang, dst_lang, context))"
            )

    def get(self, source: str, src_lang: str, dst_lang: str, context: str):
        self.ensure_db()
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "select target from translations where source=? and src_lang=? and dst_lang=? and context=?",
                (source, src_lang, dst_lang, context),
            ).fetchone()
            return row[0] if row else None

    def set(self, source: str, target: str, src_lang: str, dst_lang: str, context: str):
        self.ensure_db()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "insert or replace into translations (source, target, src_lang, dst_lang, context) values (?, ?, ?, ?, ?)",
                (source, target, src_lang, dst_lang, context),
            )


class GlossaryStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "create table if not exists glossary (source text, target text, src_lang text, dst_lang text, primary key(source, src_lang, dst_lang))"
            )

    def get_entries(self, src_lang: str, dst_lang: str):
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "select source, target from glossary where src_lang=? and dst_lang=?",
                (src_lang, dst_lang),
            ).fetchall()
            return rows

    def upsert(self, source: str, target: str, src_lang: str, dst_lang: str):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "insert or replace into glossary (source, target, src_lang, dst_lang) values (?, ?, ?, ?)",
                (source, target, src_lang, dst_lang),
            )


class TokenProtector:
    def __init__(self):
        self.pattern = re.compile(r"(\\[A-Za-z]+\[\d+\]|\\[A-Za-z]+\[.+?\]|\\[A-Za-z]+|\{.+?\}|\<.+?\>)")

    def protect(self, text: str):
        tokens = []

        def replace(match):
            tokens.append(match.group(0))
            return f"__TOK{len(tokens)-1}__"

        protected = self.pattern.sub(replace, text)
        return protected, tokens

    def restore(self, text: str, tokens: list[str]):
        for i, token in enumerate(tokens):
            text = text.replace(f"__TOK{i}__", token)
        return text


class ProviderBase:
    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        raise NotImplementedError


class OllamaProvider(ProviderBase):
    def __init__(self, model: str, endpoint: str):
        self.model = model
        self.endpoint = endpoint.rstrip("/")

    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        reasoning_level = options.get("reasoning_level", "no reasoning")
        reasoning_line = (
            "Use minimal reasoning and output only translation."
            if reasoning_level == "no reasoning"
            else f"Use {reasoning_level} reasoning effort internally and output only translation."
        )
        prompt = f"Translate from {src_lang} to {dst_lang}. Preserve RPG formatting tokens and variables. {reasoning_line} Context: {context}\n\nText:\n{text}"
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "stream": False}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=options.get("timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", text)


class OpenRouterProvider(ProviderBase):
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        reasoning_level = options.get("reasoning_level", "no reasoning")
        reasoning_line = (
            "Use minimal reasoning and output only translation."
            if reasoning_level == "no reasoning"
            else f"Use {reasoning_level} reasoning effort internally and output only translation."
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": f"Translate from {src_lang} to {dst_lang}. Preserve RPG formatting tokens and variables. {reasoning_line}",
                    },
                    {
                        "role": "user",
                        "content": f"Context: {context}\n\nText:\n{text}",
                    },
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=options.get("timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]


class DeepLProvider(ProviderBase):
    def __init__(self, api_key: str, endpoint: str):
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")

    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        payload = urllib.parse.urlencode(
            {
                "auth_key": self.api_key,
                "text": text,
                "source_lang": src_lang.upper(),
                "target_lang": dst_lang.upper(),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/v2/translate",
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(req, timeout=options.get("timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["translations"][0]["text"]


class AzureProvider(ProviderBase):
    def __init__(self, api_key: str, region: str, endpoint: str):
        self.api_key = api_key
        self.region = region
        self.endpoint = endpoint.rstrip("/")

    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        payload = json.dumps([{"Text": text}]).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/translate?api-version=3.0&from={src_lang}&to={dst_lang}",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Ocp-Apim-Subscription-Key": self.api_key,
                "Ocp-Apim-Subscription-Region": self.region,
            },
        )
        with urllib.request.urlopen(req, timeout=options.get("timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data[0]["translations"][0]["text"]


class GoogleProvider(ProviderBase):
    def __init__(self, api_key: str, endpoint: str):
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")

    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        payload = json.dumps(
            {"q": text, "source": src_lang, "target": dst_lang, "format": "text"}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/language/translate/v2?key={self.api_key}",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=options.get("timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["data"]["translations"][0]["translatedText"]


class CustomProvider(ProviderBase):
    def __init__(self, endpoint: str, api_key: str | None):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key

    def translate(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        payload = json.dumps(
            {
                "text": text,
                "source_lang": src_lang,
                "target_lang": dst_lang,
                "context": context,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers)
        with urllib.request.urlopen(req, timeout=options.get("timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("translation", text)


class TranslationEngine:
    def __init__(self, provider: ProviderBase, tm: TranslationMemory, glossary: GlossaryStore):
        self.provider = provider
        self.tm = tm
        self.glossary = glossary
        self.token_protector = TokenProtector()

    def _apply_glossary(self, text: str, src_lang: str, dst_lang: str):
        entries = self.glossary.get_entries(src_lang, dst_lang)
        placeholders = {}
        for i, (source, target) in enumerate(entries):
            if source in text:
                placeholder = f"__GLO{i}__"
                text = text.replace(source, placeholder)
                placeholders[placeholder] = target
        return text, placeholders

    def _restore_glossary(self, text: str, placeholders: dict):
        for placeholder, target in placeholders.items():
            text = text.replace(placeholder, target)
        return text

    def _is_retryable(self, exc: Exception):
        if isinstance(exc, socket.timeout):
            return True
        if isinstance(exc, urllib.error.HTTPError):
            return exc.code in {408, 429, 500, 502, 503, 504}
        if isinstance(exc, urllib.error.URLError):
            reason = exc.reason
            if isinstance(reason, socket.timeout):
                return True
            if isinstance(reason, str) and "timed out" in reason.lower():
                return True
        return False

    def translate_text(self, text: str, src_lang: str, dst_lang: str, context: str, options: dict):
        if not text:
            return text, []
        use_tm = options.get("use_tm", True)
        if use_tm:
            tm_hit = self.tm.get(text, src_lang, dst_lang, context)
            if tm_hit:
                return tm_hit, []
        protected, tokens = self.token_protector.protect(text)
        glossed, placeholders = self._apply_glossary(protected, src_lang, dst_lang)
        auto_reconnect = options.get("auto_reconnect", False)
        retries = int(options.get("retries", 0))
        attempts = retries + 1 if auto_reconnect else 1
        last_exc = None
        translated = None
        for attempt in range(attempts):
            try:
                translated = self.provider.translate(glossed, src_lang, dst_lang, context, options)
                break
            except Exception as exc:
                if not auto_reconnect or not self._is_retryable(exc):
                    raise
                last_exc = exc
                if attempt < attempts - 1:
                    time.sleep(min(2**attempt, 5))
                else:
                    raise last_exc
        translated = self._restore_glossary(translated, placeholders)
        translated = self.token_protector.restore(translated, tokens)
        errors = validate_formatting(text, translated)
        if use_tm and not errors:
            self.tm.set(text, translated, src_lang, dst_lang, context)
        return translated, errors


def validate_formatting(original: str, translated: str):
    pattern = re.compile(r"(\\[A-Za-z]+\[\d+\]|\\[A-Za-z]+\[.+?\]|\\[A-Za-z]+)")
    orig_tokens = pattern.findall(original)
    trans_tokens = pattern.findall(translated)
    errors = []
    if orig_tokens != trans_tokens:
        errors.append("formatting_mismatch")
    if "\n" in original and "\n" not in translated:
        errors.append("linebreak_missing")
    return errors


def detect_project_version(root_path: str):
    mv_candidates = [
        (root_path, os.path.join(root_path, "data"), os.path.join(root_path, "js")),
        (os.path.join(root_path, "www"), os.path.join(root_path, "www", "data"), os.path.join(root_path, "www", "js")),
    ]
    for base, data_path, js_path in mv_candidates:
        if os.path.isdir(data_path):
            if os.path.exists(os.path.join(js_path, "rmmz_core.js")):
                return "MZ", data_path
            if os.path.exists(os.path.join(js_path, "rpg_core.js")):
                return "MV", data_path
            return "MV/MZ", data_path
    vx_candidates = [os.path.join(root_path, "Data"), os.path.join(root_path, "www", "Data")]
    for data_vx in vx_candidates:
        if os.path.isdir(data_vx):
            if any(f.endswith(".rxdata") for f in os.listdir(data_vx)):
                return "XP", data_vx
            if any(f.endswith(".rvdata2") for f in os.listdir(data_vx)):
                return "VXAce", data_vx
            if any(f.endswith(".rvdata") for f in os.listdir(data_vx)):
                return "VX", data_vx
    return "Unknown", root_path


def list_project_files(data_path: str, version: str):
    files = []
    if version in {"MV", "MZ", "MV/MZ"}:
        for name in os.listdir(data_path):
            if name.endswith(".json"):
                files.append(os.path.join(data_path, name))
    else:
        for name in os.listdir(data_path):
            if name.endswith((".rxdata", ".rvdata", ".rvdata2")):
                files.append(os.path.join(data_path, name))
    return files


def extract_units_from_json(file_path: str):
    units = []
    with open(file_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    filename = os.path.basename(file_path)
    if filename.startswith("Map") and filename.endswith(".json") and isinstance(data, dict) and "events" in data:
        events = data.get("events", [])
        for e_index, event in enumerate(events):
            if not event:
                continue
            for p_index, page in enumerate(event.get("pages", [])):
                for l_index, item in enumerate(page.get("list", [])):
                    code = item.get("code")
                    if code == 401:
                        text = item.get("parameters", [""])[0]
                        unit_id = f"{file_path}:{e_index}:{p_index}:{l_index}"
                        units.append(
                            TranslationUnit(unit_id, file_path, f"events[{e_index}].pages[{p_index}].list[{l_index}].parameters[0]", text, context="map_dialog")
                        )
                    elif code == 102:
                        choices = item.get("parameters", [[]])[0]
                        for c_index, choice in enumerate(choices):
                            unit_id = f"{file_path}:{e_index}:{p_index}:{l_index}:{c_index}"
                            units.append(
                                TranslationUnit(unit_id, file_path, f"events[{e_index}].pages[{p_index}].list[{l_index}].parameters[0][{c_index}]", choice, context="choice")
                            )
                    elif code == 402:
                        params = item.get("parameters", [])
                        if len(params) == 2:
                            unit_id = f"{file_path}:{e_index}:{p_index}:{l_index}"
                            units.append(
                                TranslationUnit(unit_id, file_path, f"events[{e_index}].pages[{p_index}].list[{l_index}].parameters[1]", params[1], context="choice_answer")
                            )
    elif filename == "CommonEvents.json":
        for e_index, ev in enumerate(data):
            if not ev:
                continue
            for l_index, item in enumerate(ev.get("list", [])):
                code = item.get("code")
                if code == 401:
                    text = item.get("parameters", [""])[0]
                    unit_id = f"{file_path}:{e_index}:{l_index}"
                    units.append(
                        TranslationUnit(unit_id, file_path, f"[{e_index}].list[{l_index}].parameters[0]", text, context="common_event")
                    )
    else:
        key_fields = {"name", "description", "profile", "nickname", "message1", "message2", "message3", "message4"}

        def walk(obj, path):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in key_fields and isinstance(v, str) and v:
                        unit_id = f"{file_path}:{path}.{k}"
                        units.append(
                            TranslationUnit(unit_id, file_path, f"{path}.{k}" if path else k, v, context=filename)
                        )
                    walk(v, f"{path}.{k}" if path else k)
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    walk(v, f"{path}[{i}]")

        walk(data, "")
    return units, data


def extract_units_from_rvdata(file_path: str):
    if not rubymarshal:
        return [], None
    with open(file_path, "rb") as f:
        raw = f.read()
    data = rubymarshal.loads(raw)
    units = []
    key_fields = {"name", "description", "profile", "nickname", "message1", "message2", "message3", "message4", "note"}

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in key_fields and isinstance(v, str) and v:
                    unit_id = f"{file_path}:{path}.{k}"
                    units.append(TranslationUnit(unit_id, file_path, f"{path}.{k}" if path else k, v, context=os.path.basename(file_path)))
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")
        elif hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                if k in key_fields and isinstance(v, str) and v:
                    unit_id = f"{file_path}:{path}.{k}"
                    units.append(TranslationUnit(unit_id, file_path, f"{path}.{k}" if path else k, v, context=os.path.basename(file_path)))
                walk(v, f"{path}.{k}" if path else k)

    walk(data, "")
    return units, data


def apply_units_to_json(data, units: list[TranslationUnit]):
    def parse_tokens(key_path: str):
        tokens = []
        for match in re.finditer(r"([^\.\[\]]+)|\[(\d+)\]", key_path):
            key = match.group(1)
            index = match.group(2)
            if key is not None:
                tokens.append(("key", key))
            elif index is not None:
                tokens.append(("index", int(index)))
        return tokens

    def set_value(obj, key_path, value):
        tokens = parse_tokens(key_path)
        current = obj
        try:
            for token_type, token_value in tokens[:-1]:
                if token_type == "index":
                    if not isinstance(current, (list, tuple)) or token_value >= len(current):
                        return False
                    current = current[token_value]
                else:
                    if not isinstance(current, dict) or token_value not in current:
                        return False
                    current = current[token_value]
            last_type, last_value = tokens[-1]
            if last_type == "index":
                if not isinstance(current, (list, tuple)) or last_value >= len(current):
                    return False
                current[last_value] = value
            else:
                if not isinstance(current, dict):
                    return False
                current[last_value] = value
            return True
        except (KeyError, IndexError, TypeError):
            return False

    for unit in units:
        if unit.translated:
            set_value(data, unit.key_path, unit.translated)
    return data


def apply_units_to_rvdata(data, units: list[TranslationUnit]):
    def parse_tokens(key_path: str):
        tokens = []
        for match in re.finditer(r"([^\.\[\]]+)|\[(\d+)\]", key_path):
            key = match.group(1)
            index = match.group(2)
            if key is not None:
                tokens.append(("key", key))
            elif index is not None:
                tokens.append(("index", int(index)))
        return tokens

    def set_value(obj, key_path, value):
        tokens = parse_tokens(key_path)
        current = obj
        try:
            for token_type, token_value in tokens[:-1]:
                if token_type == "index":
                    if not isinstance(current, (list, tuple)) or token_value >= len(current):
                        return False
                    current = current[token_value]
                else:
                    if isinstance(current, dict):
                        if token_value not in current:
                            return False
                        current = current[token_value]
                    else:
                        if not hasattr(current, token_value):
                            return False
                        current = getattr(current, token_value)
            last_type, last_value = tokens[-1]
            if last_type == "index":
                if not isinstance(current, (list, tuple)) or last_value >= len(current):
                    return False
                current[last_value] = value
            else:
                if isinstance(current, dict):
                    current[last_value] = value
                else:
                    setattr(current, last_value, value)
            return True
        except (KeyError, IndexError, TypeError, AttributeError):
            return False

    for unit in units:
        if unit.translated:
            set_value(data, unit.key_path, unit.translated)
    return data


def backup_file(file_path: str, backup_root: str, timestamp: str | None = None):
    os.makedirs(backup_root, exist_ok=True)
    if not timestamp:
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    rel = os.path.relpath(file_path, os.path.dirname(backup_root))
    dest_dir = os.path.join(backup_root, timestamp, os.path.dirname(rel))
    os.makedirs(dest_dir, exist_ok=True)
    shutil.copy2(file_path, os.path.join(dest_dir, os.path.basename(file_path)))


class TranslationWorker(QtCore.QThread):
    progress_changed = QtCore.Signal(int, int)
    unit_updated = QtCore.Signal(object)
    finished = QtCore.Signal()
    error = QtCore.Signal(str)

    def __init__(self, engine: TranslationEngine, units: list[TranslationUnit], src_lang: str, dst_lang: str, options: dict):
        super().__init__()
        self.engine = engine
        self.units = units
        self.src_lang = src_lang
        self.dst_lang = dst_lang
        self.options = options
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        total = len(self.units)
        for i, unit in enumerate(self.units):
            if self._stop:
                break
            try:
                translated, errors = self.engine.translate_text(unit.original, self.src_lang, self.dst_lang, unit.context, self.options)
                unit.translated = translated
                unit.status = "error" if errors else "translated"
                self.unit_updated.emit(unit)
            except Exception as exc:
                unit.status = "error"
                self.unit_updated.emit(unit)
                self.error.emit(str(exc))
            self.progress_changed.emit(i + 1, total)
        self.finished.emit()


class DropArea(QtWidgets.QFrame):
    path_selected = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setMinimumHeight(120)
        layout = QtWidgets.QVBoxLayout(self)
        self.label = QtWidgets.QLabel("Drop game folders here")
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.label)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if os.path.isdir(path):
                self.path_selected.emit(path)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RPG Maker Universal Translator")
        self.resize(1280, 800)
        self.projects: list[ProjectInfo] = []
        self.current_project: ProjectInfo | None = None
        self.tm = TranslationMemory(os.path.join(os.getcwd(), "translation_memory.sqlite"))
        self.glossary = GlossaryStore(os.path.join(os.getcwd(), "glossary.sqlite"))
        self.provider: ProviderBase | None = None
        self.engine: TranslationEngine | None = None
        self.worker: TranslationWorker | None = None
        self.language_options = [
            ("auto", "Auto Detect"),
            ("en", "English"),
            ("id", "Indonesian"),
            ("ja", "Japanese"),
            ("zh", "Chinese"),
            ("ko", "Korean"),
            ("fr", "French"),
            ("de", "German"),
            ("es", "Spanish"),
            ("it", "Italian"),
            ("pt", "Portuguese"),
            ("ru", "Russian"),
            ("ar", "Arabic"),
            ("vi", "Vietnamese"),
            ("th", "Thai"),
        ]
        self.file_tree_updating = False
        self.table_updating = False
        self.unit_row_map = {}
        self.unit_by_id = {}
        self.file_category_checks = {}

        self.step_list = QtWidgets.QListWidget()
        self.step_list.addItems(
            [
                "1. Folder Selection",
                "2. Provider Configuration",
                "3. File Selection",
                "4. Translation Options",
                "5. Batch Processing",
                "6. Review and Edit",
                "7. Export / Import",
                "8. Game Integration",
            ]
        )
        self.step_list.setFixedWidth(220)
        self.step_list.currentRowChanged.connect(self._switch_step)

        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self._build_step1())
        self.stack.addWidget(self._build_step2())
        self.stack.addWidget(self._build_step3())
        self.stack.addWidget(self._build_step4())
        self.stack.addWidget(self._build_step5())
        self.stack.addWidget(self._build_step6())
        self.stack.addWidget(self._build_step7())
        self.stack.addWidget(self._build_step8())

        main_layout = QtWidgets.QHBoxLayout()
        main_layout.addWidget(self.step_list)
        main_layout.addWidget(self.stack)
        container = QtWidgets.QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Ready")

        self._apply_theme("light")
        self.step_list.setCurrentRow(0)

    def _switch_step(self, index):
        self.stack.setCurrentIndex(index)

    def _build_language_combo(self, default_code: str):
        combo = QtWidgets.QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        for code, label in self.language_options:
            combo.addItem(f"{label} ({code})", code)
        completer = QtWidgets.QCompleter(combo.model(), combo)
        completer.setCaseSensitivity(QtCore.Qt.CaseInsensitive)
        completer.setFilterMode(QtCore.Qt.MatchContains)
        combo.setCompleter(completer)
        index = combo.findData(default_code)
        if index >= 0:
            combo.setCurrentIndex(index)
        return combo

    def _build_step1(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        self.drop_area = DropArea()
        self.drop_area.path_selected.connect(self._add_project)
        self.project_list = QtWidgets.QListWidget()
        self.project_list.currentRowChanged.connect(self._select_project)
        browse_button = QtWidgets.QPushButton("Browse Folder")
        browse_button.clicked.connect(self._browse_folder)
        layout.addWidget(self.drop_area)
        layout.addWidget(browse_button)
        layout.addWidget(QtWidgets.QLabel("Projects"))
        layout.addWidget(self.project_list)
        return widget

    def _build_step2(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(widget)
        self.provider_combo = QtWidgets.QComboBox()
        self.provider_combo.addItems(["Ollama", "OpenRouter", "DeepL", "Google", "Azure", "Custom"])
        self.provider_combo.currentTextChanged.connect(self._update_provider_fields)
        self.api_key_input = QtWidgets.QLineEdit()
        self.model_input = QtWidgets.QLineEdit()
        self.endpoint_input = QtWidgets.QLineEdit()
        self.region_input = QtWidgets.QLineEdit()
        self.save_provider_button = QtWidgets.QPushButton("Apply Provider Settings")
        self.save_provider_button.clicked.connect(self._apply_provider_settings)
        layout.addRow("Provider", self.provider_combo)
        layout.addRow("API Key", self.api_key_input)
        layout.addRow("Model", self.model_input)
        layout.addRow("Endpoint", self.endpoint_input)
        layout.addRow("Region", self.region_input)
        layout.addRow(self.save_provider_button)
        self._update_provider_fields(self.provider_combo.currentText())
        return widget

    def _build_step3(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        category_box = QtWidgets.QGroupBox("Categories")
        category_layout = QtWidgets.QGridLayout(category_box)
        categories = [
            "Actors",
            "Armors",
            "Enemies",
            "Items",
            "Skills",
            "Weapons",
            "States",
            "Classes",
            "Maps",
            "CommonEvents",
            "System",
        ]
        for i, name in enumerate(categories):
            checkbox = QtWidgets.QCheckBox(name)
            checkbox.toggled.connect(self._apply_category_filter)
            self.file_category_checks[name] = checkbox
            category_layout.addWidget(checkbox, i // 3, i % 3)
        self.file_tree = QtWidgets.QTreeWidget()
        self.file_tree.setHeaderLabels(["Project Files"])
        self.file_tree.itemChanged.connect(self._on_file_item_changed)
        self.refresh_files_button = QtWidgets.QPushButton("Refresh Files")
        self.refresh_files_button.clicked.connect(self._refresh_files)
        layout.addWidget(category_box)
        layout.addWidget(self.refresh_files_button)
        layout.addWidget(self.file_tree)
        return widget

    def _build_step4(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QFormLayout(widget)
        self.source_lang_input = self._build_language_combo(default_code="en")
        self.target_lang_input = self._build_language_combo(default_code="id")
        self.quality_combo = QtWidgets.QComboBox()
        self.quality_combo.addItems(["fast", "balanced", "high"])
        self.reasoning_combo = QtWidgets.QComboBox()
        self.reasoning_combo.addItems(["no reasoning", "low", "mid", "high"])
        self.auto_reconnect_check = QtWidgets.QCheckBox()
        self.auto_reconnect_check.setChecked(True)
        self.retry_spin = QtWidgets.QSpinBox()
        self.retry_spin.setRange(0, 10)
        self.retry_spin.setValue(2)
        self.parallel_spin = QtWidgets.QSpinBox()
        self.parallel_spin.setRange(1, 16)
        self.parallel_spin.setValue(4)
        self.use_tm_check = QtWidgets.QCheckBox()
        self.use_tm_check.setChecked(True)
        self.reset_tm_button = QtWidgets.QPushButton("Reset Translation Memory")
        self.reset_tm_button.clicked.connect(self._reset_translation_memory)
        self.max_len_spin = QtWidgets.QSpinBox()
        self.max_len_spin.setRange(10, 120)
        self.max_len_spin.setValue(44)
        layout.addRow("Source Language", self.source_lang_input)
        layout.addRow("Target Language", self.target_lang_input)
        layout.addRow("Quality", self.quality_combo)
        layout.addRow("Reasoning Level", self.reasoning_combo)
        layout.addRow("Auto Reconnect", self.auto_reconnect_check)
        layout.addRow("Max Retries", self.retry_spin)
        layout.addRow("Parallel Workers", self.parallel_spin)
        layout.addRow("Use Translation Memory", self.use_tm_check)
        layout.addRow(self.reset_tm_button)
        layout.addRow("Dialog Max Length", self.max_len_spin)
        return widget

    def _build_step5(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_label = QtWidgets.QLabel("Ready")
        self.start_button = QtWidgets.QPushButton("Start Translation")
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self._start_translation)
        self.stop_button.clicked.connect(self._stop_translation)
        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.start_button)
        layout.addWidget(self.stop_button)
        return widget

    def _build_step6(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        self.search_input = QtWidgets.QLineEdit()
        self.search_input.setPlaceholderText("Search")
        self.search_input.textChanged.connect(self._filter_units)
        button_row = QtWidgets.QHBoxLayout()
        self.retranslate_selected_button = QtWidgets.QPushButton("Re-translate Selected")
        self.retranslate_errors_button = QtWidgets.QPushButton("Re-translate Errors")
        self.retranslate_selected_button.clicked.connect(self._retranslate_selected)
        self.retranslate_errors_button.clicked.connect(self._retranslate_errors)
        button_row.addWidget(self.retranslate_selected_button)
        button_row.addWidget(self.retranslate_errors_button)
        self.unit_table = QtWidgets.QTableWidget(0, 5)
        self.unit_table.setHorizontalHeaderLabels(["File", "Key", "Original", "Translated", "Status"])
        self.unit_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.unit_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.unit_table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.unit_table.itemChanged.connect(self._on_unit_item_changed)
        layout.addWidget(self.search_input)
        layout.addLayout(button_row)
        layout.addWidget(self.unit_table)
        return widget

    def _build_step7(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        self.export_json_button = QtWidgets.QPushButton("Export JSON")
        self.export_csv_button = QtWidgets.QPushButton("Export CSV")
        self.export_xlsx_button = QtWidgets.QPushButton("Export XLSX")
        self.export_po_button = QtWidgets.QPushButton("Export PO")
        self.import_button = QtWidgets.QPushButton("Import Translation")
        self.export_json_button.clicked.connect(lambda: self._export_units("json"))
        self.export_csv_button.clicked.connect(lambda: self._export_units("csv"))
        self.export_xlsx_button.clicked.connect(lambda: self._export_units("xlsx"))
        self.export_po_button.clicked.connect(lambda: self._export_units("po"))
        self.import_button.clicked.connect(self._import_units)
        layout.addWidget(self.export_json_button)
        layout.addWidget(self.export_csv_button)
        layout.addWidget(self.export_xlsx_button)
        layout.addWidget(self.export_po_button)
        layout.addWidget(self.import_button)
        return widget

    def _build_step8(self):
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        self.apply_button = QtWidgets.QPushButton("Apply Translations to Game Files")
        self.rollback_list = QtWidgets.QListWidget()
        self.rollback_button = QtWidgets.QPushButton("Rollback Selected Backup")
        self.apply_button.clicked.connect(self._apply_translations)
        self.rollback_button.clicked.connect(self._rollback_backup)
        layout.addWidget(self.apply_button)
        layout.addWidget(QtWidgets.QLabel("Backups"))
        layout.addWidget(self.rollback_list)
        layout.addWidget(self.rollback_button)
        return widget

    def _apply_theme(self, mode: str):
        if mode == "dark":
            self.setStyleSheet(
                "QMainWindow { background: #1e1e1e; color: #f0f0f0; }"
                "QWidget { color: #f0f0f0; }"
                "QLineEdit, QComboBox, QTreeWidget, QTableWidget { background: #2b2b2b; color: #f0f0f0; }"
                "QPushButton { background: #3a3a3a; padding: 6px; }"
            )
        else:
            self.setStyleSheet("")

    def _browse_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Game Folder")
        if path:
            self._add_project(path)

    def _select_project(self, index: int):
        if index < 0 or index >= len(self.projects):
            return
        self.current_project = self.projects[index]
        self._refresh_files()

    def _add_project(self, path: str):
        version, data_path = detect_project_version(path)
        project = ProjectInfo(path, version, data_path, list_project_files(data_path, version))
        self.projects.append(project)
        self.project_list.addItem(f"{os.path.basename(path)} [{version}]")
        self.project_list.setCurrentRow(len(self.projects) - 1)
        self.current_project = project
        self._refresh_files()
        if version == "Unknown" or not project.files:
            QtWidgets.QMessageBox.warning(
                self,
                "Project Detected",
                "No data files found. Make sure you selected the game folder that contains data or www/data.",
            )

    def _update_provider_fields(self, provider_name: str):
        self.api_key_input.setEnabled(provider_name not in {"Ollama"})
        self.model_input.setEnabled(provider_name in {"Ollama", "OpenRouter"})
        self.endpoint_input.setEnabled(provider_name in {"Ollama", "DeepL", "Google", "Azure", "Custom"})
        self.region_input.setEnabled(provider_name == "Azure")
        self.api_key_input.setPlaceholderText("" if provider_name != "Ollama" else "Not required for Ollama")
        if provider_name == "Ollama":
            self.endpoint_input.setPlaceholderText("http://localhost:11434")
            self.model_input.setPlaceholderText("llama3")
        elif provider_name == "OpenRouter":
            self.model_input.setPlaceholderText("openrouter/auto")
        elif provider_name == "DeepL":
            self.endpoint_input.setPlaceholderText("https://api-free.deepl.com")
        elif provider_name == "Google":
            self.endpoint_input.setPlaceholderText("https://translation.googleapis.com")
        elif provider_name == "Azure":
            self.endpoint_input.setPlaceholderText("https://api.cognitive.microsofttranslator.com")
        elif provider_name == "Custom":
            self.endpoint_input.setPlaceholderText("https://example.com/translate")

    def _apply_provider_settings(self):
        name = self.provider_combo.currentText()
        api_key = self.api_key_input.text().strip()
        model = self.model_input.text().strip()
        endpoint = self.endpoint_input.text().strip()
        region = self.region_input.text().strip()
        if name in {"OpenRouter", "DeepL", "Google", "Azure"} and not api_key:
            QtWidgets.QMessageBox.warning(self, "Provider Settings", "API key is required")
            return
        if name == "Ollama" and not endpoint:
            endpoint = "http://localhost:11434"
        if name == "Ollama" and not model:
            model = "llama3"
        if name == "Ollama":
            self.provider = OllamaProvider(model or "llama3", endpoint or "http://localhost:11434")
        elif name == "OpenRouter":
            self.provider = OpenRouterProvider(api_key, model or "openrouter/auto")
        elif name == "DeepL":
            self.provider = DeepLProvider(api_key, endpoint or "https://api-free.deepl.com")
        elif name == "Google":
            self.provider = GoogleProvider(api_key, endpoint or "https://translation.googleapis.com")
        elif name == "Azure":
            self.provider = AzureProvider(api_key, region, endpoint or "https://api.cognitive.microsofttranslator.com")
        else:
            if not endpoint:
                QtWidgets.QMessageBox.warning(self, "Provider Settings", "Endpoint is required")
                return
            self.provider = CustomProvider(endpoint, api_key if api_key else None)
        self.engine = TranslationEngine(self.provider, self.tm, self.glossary)
        self._test_provider_connection()

    def _reset_translation_memory(self):
        if self.worker and self.worker.isRunning():
            QtWidgets.QMessageBox.warning(self, "Reset Translation Memory", "Stop translation before resetting memory")
            return
        db_path = self.tm.db_path
        try:
            if os.path.exists(db_path):
                os.remove(db_path)
            self.tm = TranslationMemory(db_path)
            if self.engine:
                self.engine.tm = self.tm
            self.status_bar.showMessage("Translation memory reset")
            QtWidgets.QMessageBox.information(self, "Reset Translation Memory", "Translation memory has been reset")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Reset Translation Memory", f"Failed to reset memory: {exc}")

    def _test_provider_connection(self):
        if not self.engine:
            return
        src = self.source_lang_input.currentData() if hasattr(self, "source_lang_input") else "en"
        dst = self.target_lang_input.currentData() if hasattr(self, "target_lang_input") else "id"
        if src == "auto":
            src = "en"
        if dst == "auto":
            dst = "id"
        sample = "Connection test"
        reasoning_level = self.reasoning_combo.currentText() if hasattr(self, "reasoning_combo") else "no reasoning"
        auto_reconnect = self.auto_reconnect_check.isChecked() if hasattr(self, "auto_reconnect_check") else False
        retries = self.retry_spin.value() if hasattr(self, "retry_spin") else 0
        options = {"timeout": 20, "reasoning_level": reasoning_level, "auto_reconnect": auto_reconnect, "retries": retries, "use_tm": False}
        try:
            translated, errors = self.engine.translate_text(sample, src, dst, "provider_test", options)
            if not translated:
                raise ValueError("Empty response")
            message = f"Success: {sample} -> {translated}"
            if errors:
                message += f"\nWarning: {', '.join(errors)}"
            QtWidgets.QMessageBox.information(self, "Provider Test", message)
            self.status_bar.showMessage("Provider connected")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Provider Test", f"Failed: {exc}")
            self.status_bar.showMessage("Provider connection failed")

    def _refresh_files(self):
        self.file_tree.clear()
        if not self.current_project:
            self.status_bar.showMessage("No project selected")
            return
        self.file_tree_updating = True
        root_item = QtWidgets.QTreeWidgetItem([os.path.basename(self.current_project.root_path)])
        root_item.setCheckState(0, QtCore.Qt.Unchecked)
        if not self.current_project.files:
            self.status_bar.showMessage("No data files detected")
        for file_path in self.current_project.files:
            child = QtWidgets.QTreeWidgetItem([os.path.basename(file_path)])
            child.setData(0, QtCore.Qt.UserRole, file_path)
            child.setCheckState(0, QtCore.Qt.Unchecked)
            root_item.addChild(child)
        self.file_tree.addTopLevelItem(root_item)
        self.file_tree.expandAll()
        self.file_tree_updating = False
        self._load_units_preview()

    def _on_file_item_changed(self, item, column):
        if self.file_tree_updating:
            return
        if item.data(0, QtCore.Qt.UserRole) is None:
            self.file_tree_updating = True
            for i in range(item.childCount()):
                child = item.child(i)
                child.setCheckState(0, item.checkState(0))
            self.file_tree_updating = False
        self._load_units_preview()

    def _load_units_preview(self):
        if not self.current_project:
            return
        units = self._collect_units()
        self._render_units(units)
        self.status_bar.showMessage(f"Loaded {len(units)} strings")

    def _category_patterns(self, category: str):
        if not self.current_project or self.current_project.version not in {"MV", "MZ", "MV/MZ"}:
            return []
        mapping = {
            "Actors": ["Actors.json"],
            "Armors": ["Armors.json"],
            "Enemies": ["Enemies.json"],
            "Items": ["Items.json"],
            "Skills": ["Skills.json"],
            "Weapons": ["Weapons.json"],
            "States": ["States.json"],
            "Classes": ["Classes.json"],
            "Maps": ["MapInfos.json", "Map*.json"],
            "CommonEvents": ["CommonEvents.json"],
            "System": ["System.json"],
        }
        return mapping.get(category, [])

    def _apply_category_filter(self):
        if not self.current_project:
            return
        checkbox = self.sender()
        category = None
        for name, cb in self.file_category_checks.items():
            if cb is checkbox:
                category = name
                break
        if not category:
            return
        patterns = self._category_patterns(category)
        if not patterns:
            return
        for file_path in self.current_project.files:
            filename = os.path.basename(file_path)
            if any(fnmatch(filename, pattern) for pattern in patterns):
                self._set_file_checked(file_path, checkbox.isChecked())
        self._load_units_preview()

    def _set_file_checked(self, file_path: str, checked: bool):
        self.file_tree_updating = True
        for i in range(self.file_tree.topLevelItemCount()):
            root = self.file_tree.topLevelItem(i)
            for j in range(root.childCount()):
                item = root.child(j)
                if item.data(0, QtCore.Qt.UserRole) == file_path:
                    state = QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked
                    item.setCheckState(0, state)
        self.file_tree_updating = False

    def _selected_files(self):
        files = []
        for i in range(self.file_tree.topLevelItemCount()):
            root = self.file_tree.topLevelItem(i)
            for j in range(root.childCount()):
                item = root.child(j)
                if item.checkState(0) == QtCore.Qt.Checked:
                    files.append(item.data(0, QtCore.Qt.UserRole))
        return files

    def _collect_units(self):
        if not self.current_project:
            return []
        units = []
        self.current_project.units.clear()
        for file_path in self._selected_files():
            if file_path.endswith(".json"):
                try:
                    file_units, _ = extract_units_from_json(file_path)
                    units.extend(file_units)
                except Exception as exc:
                    QtWidgets.QMessageBox.warning(self, "Parser Error", f"Failed to read {file_path}\n{exc}")
            elif file_path.endswith((".rxdata", ".rvdata", ".rvdata2")):
                if not rubymarshal:
                    QtWidgets.QMessageBox.warning(self, "Parser Error", "rubymarshal is not installed")
                    continue
                try:
                    file_units, _ = extract_units_from_rvdata(file_path)
                    units.extend(file_units)
                except Exception as exc:
                    QtWidgets.QMessageBox.warning(self, "Parser Error", f"Failed to read {file_path}\n{exc}")
        self.current_project.units = units
        return units

    def _start_translation(self):
        if not self.current_project:
            QtWidgets.QMessageBox.warning(self, "Start Translation", "Please select a game folder first")
            return
        if not self.engine:
            QtWidgets.QMessageBox.warning(self, "Start Translation", "Provider is not configured")
            return
        units = self._collect_units()
        if not units:
            QtWidgets.QMessageBox.warning(
                self,
                "Start Translation",
                "No text found. Make sure files are selected in Step 3 and data folder is detected.",
            )
            return
        src = self.source_lang_input.currentData()
        dst = self.target_lang_input.currentData()
        reasoning_level = self.reasoning_combo.currentText()
        auto_reconnect = self.auto_reconnect_check.isChecked()
        retries = self.retry_spin.value()
        use_tm = self.use_tm_check.isChecked()
        if use_tm:
            self.tm.ensure_db()
        options = {
            "timeout": 120,
            "reasoning_level": reasoning_level,
            "auto_reconnect": auto_reconnect,
            "retries": retries,
            "use_tm": use_tm,
        }
        self.worker = TranslationWorker(self.engine, units, src, dst, options)
        self.worker.progress_changed.connect(self._update_progress)
        self.worker.unit_updated.connect(self._update_unit)
        self.worker.finished.connect(self._translation_finished)
        self.worker.error.connect(self._translation_error)
        self.progress_bar.setMaximum(len(units))
        self.progress_bar.setValue(0)
        self.progress_label.setText("Running")
        self.status_bar.showMessage(f"Translating {len(units)} strings")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.worker.start()

    def _stop_translation(self):
        if self.worker:
            self.worker.stop()
            self.progress_label.setText("Stopping...")
            self.status_bar.showMessage("Stopping process")

    def _translation_finished(self):
        self.progress_label.setText("Completed")
        self.status_bar.showMessage("Completed")
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self._render_units(self.current_project.units if self.current_project else [])

    def _translation_error(self, message: str):
        QtWidgets.QMessageBox.warning(self, "Translation Error", message)

    def _update_progress(self, current: int, total: int):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)

    def _update_unit(self, unit: TranslationUnit):
        if not self.current_project:
            return
        self.unit_by_id[unit.unit_id] = unit
        row = self.unit_row_map.get(unit.unit_id)
        self.table_updating = True
        if row is None:
            row = self.unit_table.rowCount()
            self.unit_table.insertRow(row)
            self.unit_row_map[unit.unit_id] = row
        self._set_row_data(row, unit)
        self.table_updating = False

    def _render_units(self, units: list[TranslationUnit]):
        self.table_updating = True
        self.unit_table.setRowCount(0)
        self.unit_row_map = {}
        self.unit_by_id = {u.unit_id: u for u in units}
        for unit in units:
            row = self.unit_table.rowCount()
            self.unit_table.insertRow(row)
            self.unit_row_map[unit.unit_id] = row
            self._set_row_data(row, unit)
        self.table_updating = False

    def _set_row_data(self, row: int, unit: TranslationUnit):
        file_item = QtWidgets.QTableWidgetItem(os.path.basename(unit.file_path))
        file_item.setData(QtCore.Qt.UserRole, unit.unit_id)
        key_item = QtWidgets.QTableWidgetItem(unit.key_path)
        original_item = QtWidgets.QTableWidgetItem(unit.original)
        translated_item = QtWidgets.QTableWidgetItem(unit.translated)
        translated_item.setData(QtCore.Qt.UserRole, unit.unit_id)
        status_item = QtWidgets.QTableWidgetItem(unit.status)
        for item in [file_item, key_item, original_item, status_item]:
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
        self.unit_table.setItem(row, 0, file_item)
        self.unit_table.setItem(row, 1, key_item)
        self.unit_table.setItem(row, 2, original_item)
        self.unit_table.setItem(row, 3, translated_item)
        self.unit_table.setItem(row, 4, status_item)
        self._apply_row_style(row, unit.status)

    def _apply_row_style(self, row: int, status: str):
        for col in range(self.unit_table.columnCount()):
            item = self.unit_table.item(row, col)
            if not item:
                continue
            if status == "error":
                item.setBackground(QtGui.QBrush(QtGui.QColor(120, 30, 30)))
                item.setForeground(QtGui.QBrush(QtGui.QColor(255, 255, 255)))
            else:
                item.setBackground(QtGui.QBrush())
                item.setForeground(QtGui.QBrush())

    def _on_unit_item_changed(self, item: QtWidgets.QTableWidgetItem):
        if self.table_updating:
            return
        if item.column() != 3:
            return
        row = item.row()
        id_item = self.unit_table.item(row, 0)
        if not id_item:
            return
        unit_id = id_item.data(QtCore.Qt.UserRole)
        unit = self.unit_by_id.get(unit_id)
        if not unit:
            return
        unit.translated = item.text()
        unit.status = "edited"
        self.table_updating = True
        status_item = self.unit_table.item(row, 4)
        if status_item:
            status_item.setText(unit.status)
        self._apply_row_style(row, unit.status)
        self.table_updating = False

    def _retranslate_selected(self):
        if not self.current_project:
            return
        selected = []
        for index in self.unit_table.selectionModel().selectedRows():
            row = index.row()
            item = self.unit_table.item(row, 0)
            if not item:
                continue
            unit_id = item.data(QtCore.Qt.UserRole)
            unit = self.unit_by_id.get(unit_id)
            if unit:
                selected.append(unit)
        self._retranslate_units(selected)

    def _retranslate_errors(self):
        if not self.current_project:
            return
        errors = [u for u in self.current_project.units if u.status == "error"]
        self._retranslate_units(errors)

    def _retranslate_units(self, units: list[TranslationUnit]):
        if not units:
            return
        if not self.engine:
            QtWidgets.QMessageBox.warning(self, "Re-translate", "Provider is not configured")
            return
        if self.worker and self.worker.isRunning():
            QtWidgets.QMessageBox.warning(self, "Re-translate", "Translation is already running")
            return
        src = self.source_lang_input.currentData()
        dst = self.target_lang_input.currentData()
        reasoning_level = self.reasoning_combo.currentText()
        auto_reconnect = self.auto_reconnect_check.isChecked()
        retries = self.retry_spin.value()
        use_tm = self.use_tm_check.isChecked()
        if use_tm:
            self.tm.ensure_db()
        options = {
            "timeout": 120,
            "reasoning_level": reasoning_level,
            "auto_reconnect": auto_reconnect,
            "retries": retries,
            "use_tm": use_tm,
        }
        for unit in units:
            unit.status = "pending"
            row = self.unit_row_map.get(unit.unit_id)
            if row is not None:
                self.table_updating = True
                status_item = self.unit_table.item(row, 4)
                if status_item:
                    status_item.setText(unit.status)
                self._apply_row_style(row, unit.status)
                self.table_updating = False
        self.worker = TranslationWorker(self.engine, units, src, dst, options)
        self.worker.progress_changed.connect(self._update_progress)
        self.worker.unit_updated.connect(self._update_unit)
        self.worker.finished.connect(self._translation_finished)
        self.worker.error.connect(self._translation_error)
        self.progress_bar.setMaximum(len(units))
        self.progress_bar.setValue(0)
        self.progress_label.setText("Retranslating")
        self.status_bar.showMessage(f"Retranslating {len(units)} strings")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.worker.start()

    def _filter_units(self, text: str):
        if not self.current_project:
            return
        text = text.lower()
        filtered = [
            u
            for u in self.current_project.units
            if text in u.original.lower() or text in u.translated.lower()
        ]
        self._render_units(filtered)

    def _export_units(self, format_name: str):
        if not self.current_project:
            return
        units = self.current_project.units
        if not units:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export", "", f"*.{format_name}")
        if not path:
            return
        if format_name == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump([u.__dict__ for u in units], f, ensure_ascii=False, indent=2)
        elif format_name == "csv":
            with open(path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["file_path", "key_path", "original", "translated", "status", "context"])
                for u in units:
                    writer.writerow([u.file_path, u.key_path, u.original, u.translated, u.status, u.context])
        elif format_name == "xlsx":
            try:
                import openpyxl
            except ImportError:
                QtWidgets.QMessageBox.warning(self, "Export Error", "openpyxl is not installed")
                return
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.append(["file_path", "key_path", "original", "translated", "status", "context"])
            for u in units:
                ws.append([u.file_path, u.key_path, u.original, u.translated, u.status, u.context])
            wb.save(path)
        elif format_name == "po":
            try:
                import polib
            except ImportError:
                QtWidgets.QMessageBox.warning(self, "Export Error", "polib is not installed")
                return
            po = polib.POFile()
            for u in units:
                entry = polib.POEntry(msgid=u.original, msgstr=u.translated or "", comment=u.key_path)
                po.append(entry)
            po.save(path)

    def _import_units(self):
        if not self.current_project:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import", "", "Translation Files (*.json *.csv *.xlsx *.po)")
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        units_map = {u.unit_id: u for u in self.current_project.units}
        if ext == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                unit = units_map.get(item.get("unit_id"))
                if unit:
                    unit.translated = item.get("translated", unit.translated)
                    unit.status = item.get("status", unit.status)
        elif ext == ".csv":
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for unit in self.current_project.units:
                        if unit.file_path == row["file_path"] and unit.key_path == row["key_path"]:
                            unit.translated = row["translated"]
                            unit.status = row.get("status", unit.status)
        elif ext == ".xlsx":
            try:
                import openpyxl
            except ImportError:
                QtWidgets.QMessageBox.warning(self, "Import Error", "openpyxl is not installed")
                return
            wb = openpyxl.load_workbook(path)
            ws = wb.active
            rows = list(ws.iter_rows(values_only=True))
            headers = rows[0]
            for row in rows[1:]:
                data = dict(zip(headers, row))
                for unit in self.current_project.units:
                    if unit.file_path == data.get("file_path") and unit.key_path == data.get("key_path"):
                        unit.translated = data.get("translated", unit.translated)
                        unit.status = data.get("status", unit.status)
        elif ext == ".po":
            try:
                import polib
            except ImportError:
                QtWidgets.QMessageBox.warning(self, "Import Error", "polib is not installed")
                return
            po = polib.pofile(path)
            for entry in po:
                for unit in self.current_project.units:
                    if unit.original == entry.msgid and unit.key_path == entry.comment:
                        unit.translated = entry.msgstr
                        unit.status = "translated" if entry.msgstr else unit.status
        self._render_units(self.current_project.units)

    def _apply_translations(self):
        if not self.current_project:
            return
        backup_root = os.path.join(self.current_project.root_path, "translation_backups")
        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        errors = []
        file_map = {}
        for unit in self.current_project.units:
            file_map.setdefault(unit.file_path, []).append(unit)
        for file_path, units in file_map.items():
            backup_file(file_path, backup_root, timestamp)
            try:
                if file_path.endswith(".json"):
                    with open(file_path, "r", encoding="utf-8-sig") as f:
                        data = json.load(f)
                    data = apply_units_to_json(data, units)
                    with open(file_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                elif file_path.endswith((".rxdata", ".rvdata", ".rvdata2")) and rubymarshal:
                    with open(file_path, "rb") as f:
                        data = rubymarshal.loads(f.read())
                    data = apply_units_to_rvdata(data, units)
                    with open(file_path, "wb") as f:
                        f.write(rubymarshal.dumps(data))
            except Exception as exc:
                errors.append(f"{os.path.basename(file_path)}: {exc}")
        self._load_backups()
        if errors:
            QtWidgets.QMessageBox.warning(self, "Apply Translations", "\n".join(errors[:10]))

    def _load_backups(self):
        self.rollback_list.clear()
        if not self.current_project:
            return
        backup_root = os.path.join(self.current_project.root_path, "translation_backups")
        if not os.path.isdir(backup_root):
            return
        timestamps = sorted(os.listdir(backup_root), reverse=True)
        for ts in timestamps:
            self.rollback_list.addItem(ts)

    def _rollback_backup(self):
        if not self.current_project:
            return
        item = self.rollback_list.currentItem()
        if not item:
            return
        timestamp = item.text()
        backup_root = os.path.join(self.current_project.root_path, "translation_backups", timestamp)
        if not os.path.isdir(backup_root):
            return
        for root, _, files in os.walk(backup_root):
            for name in files:
                backup_file_path = os.path.join(root, name)
                rel = os.path.relpath(backup_file_path, backup_root)
                dest = os.path.join(self.current_project.root_path, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(backup_file_path, dest)


def run_app():
    app = QtWidgets.QApplication([])
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    run_app()
