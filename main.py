# main.py
import sys
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QFrame, QProgressBar
)
from PySide6.QtGui import (
    QPixmap, QFont, QPainter, QPen, QColor, QPainterPath
)
from PySide6.QtCore import Qt, QRect


IMG_SIZE = (128, 128)


def preprocess_image(path: str):

    img = tf.keras.utils.load_img(path)
    x = tf.keras.utils.img_to_array(img).astype(np.float32)

    h, w = x.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    x = x[y0:y0 + s, x0:x0 + s]

    x = tf.image.resize(x, IMG_SIZE).numpy()

    x = np.expand_dims(x, axis=0)
    return x


class IconButton(QPushButton):

    def __init__(self, text="", icon_type="folder", primary=True):
        super().__init__(text)
        self.icon_type = icon_type
        self.primary = primary
        self.setMinimumHeight(44)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        icon_size = 18
        icon_rect = QRect(16, (self.height() - icon_size) // 2, icon_size, icon_size)

        if self.icon_type == "folder":
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 255, 255, 200))
            painter.drawRoundedRect(icon_rect.x(), icon_rect.y() + 2, icon_size, icon_size - 4, 2, 2)
            painter.drawRoundedRect(icon_rect.x() + 2, icon_rect.y() - 1, icon_size - 4, 6, 2, 2)

        elif self.icon_type == "clear":
            painter.setPen(QPen(QColor(255, 255, 255, 160), 2))
            painter.drawLine(icon_rect.x() + 2, icon_rect.y() + 2,
                             icon_rect.x() + icon_size - 2, icon_rect.y() + icon_size - 2)
            painter.drawLine(icon_rect.x() + icon_size - 2, icon_rect.y() + 2,
                             icon_rect.x() + 2, icon_rect.y() + icon_size - 2)

        elif self.icon_type == "leaf":
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(183, 232, 106, 210))
            path = QPainterPath()
            path.moveTo(icon_rect.x() + icon_size // 2, icon_rect.y())
            path.cubicTo(icon_rect.x() + icon_size // 2 - 4, icon_rect.y() + icon_size // 2,
                         icon_rect.x() + icon_size // 2 - 2, icon_rect.y() + icon_size // 2 + 2,
                         icon_rect.x() + 2, icon_rect.y() + icon_size - 2)
            path.cubicTo(icon_rect.x() + icon_size // 2, icon_rect.y() + icon_size - 4,
                         icon_rect.x() + icon_size // 2 + 2, icon_rect.y() + icon_size // 2 + 2,
                         icon_rect.x() + icon_size - 2, icon_rect.y() + icon_size - 2)
            path.cubicTo(icon_rect.x() + icon_size // 2 + 2, icon_rect.y() + icon_size // 2,
                         icon_rect.x() + icon_size // 2 + 4, icon_rect.y() + icon_size // 2,
                         icon_rect.x() + icon_size // 2, icon_rect.y())
            painter.drawPath(path)

        elif self.icon_type == "syn":
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(255, 105, 180, 170))
            painter.drawEllipse(icon_rect.x() + 4, icon_rect.y() + 4, 4, 4)
            painter.drawEllipse(icon_rect.x() + 10, icon_rect.y() + 4, 4, 4)
            painter.drawEllipse(icon_rect.x() + 7, icon_rect.y() + 10, 4, 4)
            painter.setPen(QPen(QColor(255, 105, 180, 210), 1.5))
            painter.drawLine(icon_rect.x() + 6, icon_rect.y() + 6, icon_rect.x() + 12, icon_rect.y() + 6)
            painter.drawLine(icon_rect.x() + 6, icon_rect.y() + 6, icon_rect.x() + 9, icon_rect.y() + 12)
            painter.drawLine(icon_rect.x() + 12, icon_rect.y() + 6, icon_rect.x() + 9, icon_rect.y() + 12)


class App(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Fabric Classifier")
        self.setMinimumWidth(960)
        self.setMinimumHeight(680)

        self.setStyleSheet("""
            QWidget {
                background: #111111;  /* ✅ без фон-картинки */
                color: white;
                font-family: "Inter", "Segoe UI", "Helvetica Neue", sans-serif;
            }

            QLabel#Title {
                font-size: 26px;
                font-weight: 700;
                letter-spacing: 0.2px;
                color: rgba(255, 255, 255, 235);
            }

            QLabel#Subtitle {
                font-size: 13px;
                font-weight: 400;
                color: rgba(255, 255, 255, 180);
                margin-top: -4px;
            }

            QFrame#Card {
                background: rgba(0, 0, 0, 110);
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 24px;
            }

            QPushButton {
                font-weight: 700;
                font-size: 14px;
                padding: 12px 18px;
                border-radius: 18px;
            }

            QPushButton#PrimaryBtn {
                background: rgba(0, 0, 0, 110);
                color: white;
                border: 2px solid rgba(255, 105, 180, 160);
            }
            QPushButton#PrimaryBtn:hover { background: rgba(255, 105, 180, 160); }
            QPushButton#PrimaryBtn:pressed { background: rgba(255, 255, 255, 80); }

            QPushButton#SecondaryBtn {
                background: rgba(0, 0, 0, 90);
                color: rgba(255, 255, 255, 210);
                border: 1px solid rgba(255, 255, 255, 50);
            }
            QPushButton#SecondaryBtn:hover { background: rgba(255, 255, 255, 40); }
            QPushButton#SecondaryBtn:pressed { background: rgba(255, 255, 255, 60); }

            QLabel#Pill {
                background: rgba(0, 0, 0, 90);
                border: 1px solid rgba(255, 255, 255, 45);
                border-radius: 999px;
                padding: 8px 14px;
                font-size: 13px;
                font-weight: 500;
                color: rgba(255, 255, 255, 210);
            }

            QLabel#ResultBig {
                font-size: 20px;
                font-weight: 700;
                color: rgba(255, 255, 255, 235);
                padding: 6px 0;
            }

            QLabel#Hint {
                color: rgba(255, 255, 255, 160);
                font-size: 12px;
                font-style: italic;
                padding: 4px 0;
            }

            QLabel#SectionTitle {
                font-size: 15px;
                font-weight: 700;
                color: rgba(255, 255, 255, 210);
                margin-top: 12px;
            }

            QLabel#TextBlock {
                font-size: 13px;
                color: rgba(255, 255, 255, 180);
                line-height: 1.5;
                padding: 4px 0;
            }

            QLabel#Warn {
                font-size: 12px;
                color: rgba(255, 255, 255, 210);
                background: rgba(255, 105, 180, 40);
                border: 1px solid rgba(255, 105, 180, 80);
                border-radius: 16px;
                padding: 12px 16px;
                margin: 8px 0;
            }

            QFrame#Divider {
                background: #B7E86A;
                border: none;
                border-radius: 1px;
                max-height: 1px;
            }

            QLabel#PreviewPlaceholder {
                border: 2px dashed rgba(255, 255, 255, 70);
                border-radius: 20px;
                background: rgba(0, 0, 0, 70);
                color: rgba(255, 255, 255, 180);
                font-size: 14px;
            }

            QProgressBar {
                border: 1px solid rgba(255, 255, 255, 40);
                border-radius: 12px;
                background: rgba(0, 0, 0, 70);
                height: 16px;
            }
            QProgressBar::chunk {
                border-radius: 12px;
                background: rgba(255, 105, 180, 160);
            }
        """)

        self.model = tf.keras.models.load_model("fabric_classifier.keras")
        with open("class_names.json", "r", encoding="utf-8") as f:
            self.class_names = json.load(f)

        self.recycling_tips = {
            "natural": [
                "Механічна переробка у вторинне волокно → утеплювачі, набивки, повсть",
                "Текстильний збір: натуральні тканини приймають окремо від синтетики",
                "Компостування можливе лише для 100% натуральних тканин без покриттів"
            ],
            "syn": [
                "Механічна переробка → вторинне волокно/наповнювач",
                "Хімічна переробка потребує точного типу полімеру (PET/PA)",
                "Тканини з покриттям/ламінуванням можуть не приймати у звичайний збір"
            ],
        }

        self.reuse_tips = {
            "natural": [
                "Нарізати на ганчірки для прибирання/полірування",
                "Апсайклінг: шопери, мішечки, латки на одяг",
                "Наповнювач для подушок/іграшок (чиста тканина без покриття)",
                "Еко-пакування: furoshiki, обгортка подарунків"
            ],
            "syn": [
                "Міцні ганчірки для майстерні/гаража",
                "Органайзери, косметички (синтетика краще тримає форму)",
                "Латки на рюкзаки/куртки/водовідштовхувальні речі",
                "Підкладка/захист поверхонь (під вазони, техніку)"
            ],
        }

        self.init_ui()
        self.setAcceptDrops(True)

    def init_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(20)

        header = self.create_header()
        root.addLayout(header)

        divider = QFrame()
        divider.setObjectName("Divider")
        divider.setFixedHeight(1)
        root.addWidget(divider)

        body = QHBoxLayout()
        body.setSpacing(20)

        self.card_left = self.create_preview_card()
        self.card_right = self.create_result_card()

        body.addWidget(self.card_left, 4)
        body.addWidget(self.card_right, 3)

        root.addLayout(body)

    def create_header(self):
        header = QHBoxLayout()
        header.setSpacing(16)

        title_box = QVBoxLayout()
        title_box.setSpacing(4)

        self.title = QLabel("Fabric Classifier")
        self.title.setObjectName("Title")

        # ✅ як ти просила
        self.subtitle = QLabel("AI-based fabric classification")
        self.subtitle.setObjectName("Subtitle")

        title_box.addWidget(self.title)
        title_box.addWidget(self.subtitle)

        header.addLayout(title_box)
        header.addStretch(1)
        return header

    def create_preview_card(self):
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        section_header = QHBoxLayout()
        preview_title = QLabel("Зображення тканини")
        preview_title.setStyleSheet("font-size: 15px; font-weight: 600; color: rgba(255,255,255,210);")
        section_header.addWidget(preview_title)
        section_header.addStretch()

        self.preview = QLabel()
        self.preview.setObjectName("PreviewPlaceholder")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(360)
        self.preview.setText("Перетягніть фото сюди\nабо оберіть файл")
        self.preview.setWordWrap(True)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)

        self.open_btn = IconButton("Обрати зображення", "folder", primary=True)
        self.open_btn.setObjectName("PrimaryBtn")
        self.open_btn.clicked.connect(self.pick_image)

        self.clear_btn = IconButton("Очистити", "clear", primary=False)
        self.clear_btn.setObjectName("SecondaryBtn")
        self.clear_btn.clicked.connect(self.clear_ui)

        btn_row.addWidget(self.open_btn)
        btn_row.addWidget(self.clear_btn)

        self.hint = QLabel("Порада: фотографуйте тканину крупним планом, рівне освітлення, мінімум фону")
        self.hint.setObjectName("Hint")
        self.hint.setWordWrap(True)

        layout.addLayout(section_header)
        layout.addWidget(self.preview)
        layout.addLayout(btn_row)
        layout.addWidget(self.hint)

        return card

    def create_result_card(self):
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        result_header = QLabel("Результат аналізу")
        result_header.setStyleSheet("font-size: 15px; font-weight: 600; color: rgba(255,255,255,210);")
        layout.addWidget(result_header)

        self.result_big = QLabel("Результат: —")
        self.result_big.setObjectName("ResultBig")

        self.conf_label = QLabel("Ймовірність: —")
        self.conf_label.setObjectName("Pill")

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setTextVisible(False)

        layout.addWidget(self.result_big)
        layout.addWidget(self.conf_label)
        layout.addWidget(self.conf_bar)

        self.warn = QLabel("Увага: рекомендації узагальнені. Для точної переробки потрібен точний склад тканини.")
        self.warn.setObjectName("Warn")
        self.warn.setWordWrap(True)
        layout.addWidget(self.warn)

        rec1_title = QLabel("Вторинна переробка")
        rec1_title.setObjectName("SectionTitle")
        layout.addWidget(rec1_title)

        self.rec1_text = QLabel("Оберіть фото тканини для отримання рекомендацій")
        self.rec1_text.setObjectName("TextBlock")
        self.rec1_text.setWordWrap(True)
        layout.addWidget(self.rec1_text)

        rec2_title = QLabel("Повторне використання")
        rec2_title.setObjectName("SectionTitle")
        layout.addWidget(rec2_title)

        self.rec2_text = QLabel("Ідеї для апсайклінгу з'являться після аналізу")
        self.rec2_text.setObjectName("TextBlock")
        self.rec2_text.setWordWrap(True)
        layout.addWidget(self.rec2_text)

        layout.addStretch(1)
        return card

    # ---------------- UI helpers ----------------
    def clear_ui(self):
        self.preview.setPixmap(QPixmap())
        self.preview.setText("Перетягніть фото сюди\nабо оберіть файл")
        self.result_big.setText("Результат: —")
        self.conf_label.setText("Ймовірність: —")
        self.conf_bar.setValue(0)
        self.rec1_text.setText("Оберіть фото тканини для отримання рекомендацій")
        self.rec2_text.setText("Ідеї для апсайклінгу з'являться після аналізу")

    def set_preview(self, file_path: str):
        pix = QPixmap(file_path)
        if pix.isNull():
            self.preview.setText("Не вдалося відкрити зображення")
            return

        scaled_pix = pix.scaled(
            self.preview.width() - 20,
            self.preview.height() - 20,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.preview.setPixmap(scaled_pix)
        self.preview.setText("")

    # ---------------- Prediction ----------------
    def pick_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Вибрати зображення",
            str(Path.home()),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not file_path:
            return
        self.process_file(file_path)

    def process_file(self, file_path: str):
        self.set_preview(file_path)
        label, conf = self.predict(file_path)

        if label == "natural":
            pretty = "Натуральна тканина"
        elif label == "syn":
            pretty = "Синтетична тканина"
        else:
            pretty = label

        self.result_big.setText(f"Результат: {pretty}")
        self.conf_label.setText(f"Ймовірність: {conf:.1%}")
        self.conf_bar.setValue(int(round(conf * 100)))

        rec1 = self.recycling_tips.get(label, [])
        self.rec1_text.setText("\n".join(rec1) if rec1 else "Немає рекомендацій для цього типу тканини")

        rec2 = self.reuse_tips.get(label, [])
        self.rec2_text.setText("\n".join(rec2) if rec2 else "Немає ідей для цього типу тканини")

    def predict(self, path: str):
        x = preprocess_image(path)
        probs = self.model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        return self.class_names[idx], float(probs[idx])

    # ---------------- Drag & Drop ----------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            return
        file_path = urls[0].toLocalFile()
        if file_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            self.process_file(file_path)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    font = QFont("Inter", 10)
    font.setStyleHint(QFont.SansSerif)
    app.setFont(font)

    w = App()
    w.show()
    sys.exit(app.exec())
