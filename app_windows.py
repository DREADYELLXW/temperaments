"""
Определение темперамента по музыке — Windows-приложение.

Запуск: дважды щёлкните run.bat или выполните:
    python app_windows.py
"""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from temperament_core import APP_DIR, COLORS, LABELS_RU, TemperamentClassifier

AUDIO_TYPES = [("Аудио", "*.mp3 *.wav"), ("Все файлы", "*.*")]


class TemperamentApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Темперамент музыки")
        self.minsize(720, 560)
        self.geometry("820x620")

        self.classifier = TemperamentClassifier()
        self.selected_file: Path | None = None
        self._model_loaded = False

        self._configure_style()
        self._build_ui()
        self._update_model_status()

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10), foreground="#555")
        style.configure("Result.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Desc.TLabel", font=("Segoe UI", 11), wraplength=700)
        style.configure("Big.TButton", font=("Segoe UI", 11), padding=10)

    def _build_ui(self) -> None:
        pad = {"padx": 16, "pady": 6}

        header = ttk.Frame(self)
        header.pack(fill="x", **pad)
        ttk.Label(header, text="Определение темперамента", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Загрузите музыкальный трек — нейросеть определит темперамент по аудиопризнакам.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(4, 0))

        self.status_var = tk.StringVar()
        status_frame = ttk.Frame(self)
        status_frame.pack(fill="x", **pad)
        ttk.Label(status_frame, textvariable=self.status_var, style="Subtitle.TLabel").pack(anchor="w")

        model_frame = ttk.LabelFrame(self, text="Модель нейросети", padding=12)
        model_frame.pack(fill="x", padx=16, pady=4)
        self.model_var = tk.StringVar(value="Файлы модели не найдены")
        ttk.Label(model_frame, textvariable=self.model_var, font=("Segoe UI", 9)).pack(anchor="w")
        ttk.Button(
            model_frame,
            text="Указать файлы модели (h5 и pkl)…",
            command=self._pick_model_files,
        ).pack(anchor="w", pady=(8, 0))

        file_frame = ttk.LabelFrame(self, text="Аудиофайл", padding=12)
        file_frame.pack(fill="x", padx=16, pady=8)

        self.file_var = tk.StringVar(value="Файл не выбран")
        ttk.Label(file_frame, textvariable=self.file_var, font=("Segoe UI", 10)).pack(
            anchor="w", fill="x"
        )

        btn_row = ttk.Frame(file_frame)
        btn_row.pack(fill="x", pady=(10, 0))
        ttk.Button(btn_row, text="Выбрать файл…", command=self._pick_file).pack(side="left")
        self.analyze_btn = ttk.Button(
            btn_row,
            text="Определить темперамент",
            style="Big.TButton",
            command=self._start_analysis,
            state="disabled",
        )
        self.analyze_btn.pack(side="left", padx=(12, 0))

        self.progress = ttk.Progressbar(file_frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(12, 0))

        result_frame = ttk.LabelFrame(self, text="Результат", padding=12)
        result_frame.pack(fill="both", expand=True, padx=16, pady=8)

        self.result_label = ttk.Label(result_frame, text="—", style="Result.TLabel")
        self.result_label.pack(anchor="w")

        self.confidence_var = tk.StringVar(value="")
        ttk.Label(result_frame, textvariable=self.confidence_var, style="Desc.TLabel").pack(
            anchor="w", pady=(4, 0)
        )

        self.desc_var = tk.StringVar(value="")
        ttk.Label(result_frame, textvariable=self.desc_var, style="Desc.TLabel").pack(
            anchor="w", pady=(8, 12)
        )

        self.fig = Figure(figsize=(7, 2.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=result_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._draw_empty_chart()

        footer = ttk.Label(
            self,
            text=f"Папка: {APP_DIR}",
            style="Subtitle.TLabel",
        )
        footer.pack(anchor="w", padx=16, pady=(0, 12))

    def _update_model_status(self) -> None:
        if self.classifier.is_ready:
            self.status_var.set("Модель найдена — можно анализировать треки.")
            self.model_var.set(
                f"{self.classifier.model_path.name} + {self.classifier.scaler_path.name}"
            )
        else:
            self.status_var.set(
                "Модель не найдена — укажите файлы кнопкой ниже или обучите (train.bat)."
            )
            self.model_var.set("Нужны: temperament_model.h5 и scaler.pkl")

    def _pick_model_files(self) -> None:
        model_path = filedialog.askopenfilename(
            title="Выберите файл модели",
            filetypes=[("Keras model", "*.h5"), ("All", "*.*")],
            initialdir=str(APP_DIR),
        )
        if not model_path:
            return
        scaler_path = filedialog.askopenfilename(
            title="Выберите scaler.pkl",
            filetypes=[("Pickle", "*.pkl"), ("All", "*.*")],
            initialdir=str(Path(model_path).parent),
        )
        if not scaler_path:
            return
        self.classifier = TemperamentClassifier(model_path=model_path, scaler_path=scaler_path)
        self._model_loaded = False
        self._update_model_status()
        messagebox.showinfo("Модель", "Файлы модели подключены. Можно анализировать треки.")

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите аудиофайл",
            filetypes=AUDIO_TYPES,
            initialdir=str(APP_DIR),
        )
        if not path:
            return
        self.selected_file = Path(path)
        self.file_var.set(self.selected_file.name)
        self.analyze_btn.configure(state="normal")

    def _start_analysis(self) -> None:
        if self.selected_file is None:
            return
        if not self.classifier.is_ready:
            answer = messagebox.askyesno(
                "Нет модели",
                "Нужны файлы temperament_model.h5 и scaler.pkl.\n\n"
                "Указать файлы вручную?",
            )
            if answer:
                self._pick_model_files()
            return
        if not self.classifier.is_ready:
            return

        self.analyze_btn.configure(state="disabled")
        self.progress.start(12)
        self.result_label.configure(text="Анализ…")
        self.confidence_var.set("")
        self.desc_var.set("")

        thread = threading.Thread(target=self._run_prediction, daemon=True)
        thread.start()

    def _run_prediction(self) -> None:
        try:
            if not self._model_loaded:
                self.classifier.load()
                self._model_loaded = True
            result = self.classifier.predict(self.selected_file)
            self.after(0, lambda: self._show_result(result))
        except Exception as exc:
            self.after(0, lambda: self._show_error(str(exc)))

    def _show_result(self, result: dict) -> None:
        self.progress.stop()
        self.analyze_btn.configure(state="normal")

        self.result_label.configure(text=result["label"])
        self.confidence_var.set(f"Уверенность: {result['confidence'] * 100:.1f}%")
        self.desc_var.set(result["description"])
        self._draw_chart(result["probabilities"])

    def _show_error(self, message: str) -> None:
        self.progress.stop()
        self.analyze_btn.configure(state="normal")
        self.result_label.configure(text="Ошибка")
        self.desc_var.set(message)
        messagebox.showerror("Ошибка", message)

    def _draw_empty_chart(self) -> None:
        self.ax.clear()
        self.ax.set_title("Вероятности темпераментов")
        self.ax.set_xlim(0, 100)
        self.ax.set_xlabel("Вероятность, %")
        self.ax.set_yticks([])
        self.fig.tight_layout()
        self.canvas.draw()

    def _draw_chart(self, probabilities: dict[str, float]) -> None:
        self.ax.clear()
        labels = list(LABELS_RU.values())
        values = [probabilities[name] * 100 for name in labels]
        colors = [COLORS[i] for i in range(4)]

        bars = self.ax.barh(labels, values, color=colors)
        self.ax.set_xlim(0, 100)
        self.ax.set_xlabel("Вероятность, %")
        self.ax.set_title("Распределение темпераментов")

        for bar, val in zip(bars, values):
            self.ax.text(
                min(val + 1, 92),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                fontsize=9,
            )

        self.fig.tight_layout()
        self.canvas.draw()


def main() -> None:
    app = TemperamentApp()
    app.mainloop()


if __name__ == "__main__":
    main()
