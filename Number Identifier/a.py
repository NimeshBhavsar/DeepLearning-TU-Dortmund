import tkinter as tk
from tkinter import simpledialog, messagebox
import time
import os
import json
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Configuration
# =========================
CANVAS_SIZE = 280
IMAGE_SIZE = 28
DATASET_DIR = "dataset"
os.makedirs(DATASET_DIR, exist_ok=True)

# =========================
# Simple CNN (placeholder)
# =========================
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1)
        self.fc1 = nn.Linear(32 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

model = DigitCNN()
model.eval()

# =========================
# GUI Application
# =========================
class DigitApp:
    def __init__(self, root):
        self.root = root
        root.title("Handwritten Digit – Stroke Collector")

        self.left = tk.Frame(root)
        self.right = tk.Frame(root)
        self.left.pack(side=tk.LEFT, padx=10)
        self.right.pack(side=tk.RIGHT, padx=10)

        self.canvas = tk.Canvas(
            self.left,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="white"
        )
        self.canvas.pack()

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.draw = ImageDraw.Draw(self.image)

        self.strokes = []
        self.current_stroke = []

        self.canvas.bind("<ButtonPress-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.draw_stroke)
        self.canvas.bind("<ButtonRelease-1>", self.end_stroke)

        tk.Button(self.left, text="Clear", command=self.clear).pack(fill="x")
        tk.Button(self.left, text="Save Sample", command=self.save_sample).pack(fill="x")
        tk.Button(self.left, text="Predict", command=self.predict).pack(fill="x")

        self.pred_label = tk.Label(self.right, text="Prediction:", font=("Arial", 16))
        self.pred_label.pack(pady=10)

        self.prob_text = tk.Text(self.right, height=12, width=25)
        self.prob_text.pack()

    # =====================
    # Stroke Handling
    # =====================
    def start_stroke(self, event):
        self.current_stroke = []
        self.last_x, self.last_y = event.x, event.y

    def draw_stroke(self, event):
        x, y = event.x, event.y
        t = time.time()
        self.current_stroke.append([x, y, t])

        self.canvas.create_line(
            self.last_x, self.last_y, x, y,
            width=12, fill="black", capstyle=tk.ROUND
        )
        self.draw.line(
            [self.last_x, self.last_y, x, y],
            fill=0, width=12
        )

        self.last_x, self.last_y = x, y

    def end_stroke(self, event):
        if self.current_stroke:
            self.strokes.append(self.current_stroke)

    # =====================
    # Utilities
    # =====================
    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.strokes = []
        self.current_stroke = []

    def preprocess(self):
        img = self.image.resize((IMAGE_SIZE, IMAGE_SIZE))
        arr = np.array(img) / 255.0
        arr = 1.0 - arr
        return torch.tensor(arr, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    # =====================
    # Save Dataset
    # =====================
    def save_sample(self):
        digit = simpledialog.askinteger("Label", "Which digit is this? (0–9)")
        if digit is None or digit < 0 or digit > 9:
            return

        folder = os.path.join(DATASET_DIR, str(digit))
        os.makedirs(folder, exist_ok=True)

        idx = len(os.listdir(folder)) // 2
        base = f"sample_{idx:04d}"

        # Save image
        img_path = os.path.join(folder, base + ".png")
        self.image.resize((IMAGE_SIZE, IMAGE_SIZE)).save(img_path)

        # Save stroke data
        stroke_data = {
            "digit": digit,
            "canvas_size": CANVAS_SIZE,
            "strokes": self.strokes
        }
        json_path = os.path.join(folder, base + ".json")
        with open(json_path, "w") as f:
            json.dump(stroke_data, f, indent=2)

        messagebox.showinfo("Saved", f"Saved sample for digit {digit}")
        self.clear()

    # =====================
    # Prediction
    # =====================
    def predict(self):
        x = self.preprocess()
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).numpy()[0]

        pred = int(np.argmax(probs))
        self.pred_label.config(text=f"Prediction: {pred}")

        self.prob_text.delete("1.0", tk.END)
        for i, p in enumerate(probs):
            self.prob_text.insert(tk.END, f"{i}: {p:.3f}\n")

# =========================
# Run App
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()
