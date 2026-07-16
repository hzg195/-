"""
完整 MNIST CNN 手写数字识别程序
================================
用法:
  训练 + 评估:       python mnist_cnn.py
  训练指定轮数:       python mnist_cnn.py --train --epochs 10
  预测单张图片:       python mnist_cnn.py --predict my_digit.png
  查看错误样本:       python mnist_cnn.py --analyze
  交互式手写测试:     python mnist_cnn.py --draw

依赖: pip install torch torchvision matplotlib pillow
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import argparse
import sys
import os
import sys

# 所有输出文件都写到脚本所在目录，避免相对路径导致的只读文件系统问题
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "best_mnist_cnn.pth")
DATA_DIR   = os.path.join(SCRIPT_DIR, "data")

print(f"工作目录: {SCRIPT_DIR}")

class MNIST_CNN(nn.Module):

    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.fc1     = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(dropout)
        self.fc2     = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)           
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)                   


# ==================== 1. 数据加载 ====================
def get_data_loaders(batch_size=64, data_dir=None):
    if data_dir is None:
        data_dir = DATA_DIR
    """加载 MNIST 数据集，返回训练和测试的 DataLoader"""
    transform = transforms.Compose([
        transforms.ToTensor(),                         # PIL → Tensor，值域 [0,1]
        transforms.Normalize((0.1307,), (0.3081,))     # 标准化（MNIST 的经验均值和标准差）
    ])

    train_set = datasets.MNIST(data_dir, train=True,  download=True, transform=transform)
    test_set  = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    train_ldr = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_ldr  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

    return train_ldr, test_ldr


# ==================== 3. 训练 & 评估 ====================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()                        # 清空上一步的梯度
        loss = criterion(model(images), labels)      # 前向 + 算损失
        loss.backward()                              # 反向传播
        optimizer.step()                             # 更新参数

        total_loss += loss.item()
        _, pred = model(images).max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """在测试集上评估，返回 (平均损失, 准确率%)"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item()
        _, pred = outputs.max(1)
        total   += labels.size(0)
        correct += pred.eq(labels).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train(model_path=None, epochs=5, batch_size=64, lr=0.001):
    """完整训练流程"""
    if model_path is None:
        model_path = MODEL_PATH

    # 设备选择：优先 CUDA → MPS (Apple Silicon) → CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"设备: {device}")
    print(f"模型将保存到: {model_path}")
    print(f"训练轮数: {epochs} | Batch Size: {batch_size} | 学习率: {lr}")
    print("=" * 60)

    # 数据
    train_loader, test_loader = get_data_loaders(batch_size)
    print(f"训练集: {len(train_loader.dataset)} 张 | 测试集: {len(test_loader.dataset)} 张")

    # 模型 / 损失 / 优化器
    model     = MNIST_CNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 训练循环
    best_acc = 0.0
    history  = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss,  test_acc  = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch:2d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            try:
                torch.save(model.state_dict(), model_path)
                print(f"  → 保存最佳模型 ({model_path}) — Acc: {best_acc:.2f}%")
            except OSError as e:
                print(f"  ⚠️  模型保存失败: {e}")
                print(f"  尝试写入: {os.path.dirname(model_path) or '.'}")

    print("=" * 60)
    print(f"训练完成！最佳测试准确率: {best_acc:.2f}%")

    # 训练曲线
    plot_training_curves(history)

    return model, history


# ==================== 4. 可视化 ====================
def plot_training_curves(history):
    """画出训练/测试的损失和准确率曲线"""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 损失曲线
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=6)
    ax1.plot(epochs, history["test_loss"],  "r-o", label="Test Loss",  markersize=6)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 准确率曲线
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=6)
    ax2.plot(epochs, history["test_acc"],  "r-o", label="Test Acc",  markersize=6)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(SCRIPT_DIR, "training_curves.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"训练曲线已保存至 {path}")


@torch.no_grad()
def analyze_errors(model_path=None, num_images=16, batch_size=64):
    if model_path is None:
        model_path = MODEL_PATH
    """找出模型预测错误的样本并可视化"""
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    # 加载模型
    if not os.path.exists(model_path):
        print(f"模型文件 '{model_path}' 不存在。")
        print(f"请先训练模型: python mnist_cnn.py")
        sys.exit(1)

    model = MNIST_CNN(num_classes=10).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 加载数据
    _, test_loader = get_data_loaders(batch_size)

    # 收集错误样本
    misclassified = []
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, pred = outputs.max(1)

        wrong_mask = ~pred.eq(labels)
        for i in range(len(images)):
            if wrong_mask[i] and len(misclassified) < num_images:
                misclassified.append({
                    "image": images[i].cpu(),
                    "true": labels[i].item(),
                    "pred": pred[i].item()
                })
        if len(misclassified) >= num_images:
            break

    if not misclassified:
        print("未发现预测错误——模型可能达到了 100% 准确率！")
        return

    # 画图
    cols = 4
    rows = (len(misclassified) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 3))
    axes = axes.flat if rows > 1 else [axes] if cols == 1 else axes

    for i, item in enumerate(misclassified):
        axes[i].imshow(item["image"].squeeze(), cmap="gray")
        axes[i].set_title(f"True: {item['true']}  Pred: {item['pred']}",
                         color="red", fontsize=13, fontweight="bold")
        axes[i].axis("off")

    for i in range(len(misclassified), len(axes)):
        axes[i].axis("off")

    plt.suptitle("Misclassified Samples", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(SCRIPT_DIR, "misclassified.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"展示了 {len(misclassified)} 个错误样本 → {path}")


# ==================== 5. 单张图片预测 ====================
def predict_image(image_path, model_path=None):
    if model_path is None:
        model_path = MODEL_PATH
    """预测单张手写数字图片，自动处理背景色反转"""
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")

    # 加载模型
    model = MNIST_CNN(num_classes=10).to(device)
    if not os.path.exists(model_path):
        print(f"模型文件 {model_path} 不存在，请先训练: python mnist_cnn.py --train")
        sys.exit(1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 读图 → 灰度 → 28×28
    img = Image.open(image_path).convert("L")
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img_tensor = transforms.ToTensor()(img)          # (1, 28, 28)，值域 [0,1]

    # 自动检测背景色：边缘平均值 > 0.5 → 白底黑字，需要反转
    edge_pixels = torch.cat([
        img_tensor[:, 0, :], img_tensor[:, -1, :],
        img_tensor[:, :, 0], img_tensor[:, :, -1]
    ])
    if edge_pixels.mean() > 0.5:
        img_tensor = 1.0 - img_tensor                # 反转成黑底白字
        print("检测到白底黑字图片，已自动反转")

    # 标准化（与训练时一致）
    img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)
    img_tensor = img_tensor.unsqueeze(0).to(device)  # 加 batch 维度

    # 预测
    with torch.no_grad():
        output  = model(img_tensor)
        probs   = torch.softmax(output, dim=1)
        conf, pred = probs.max(1)
        pred = pred.item()
        conf = conf.item()

    # 输出结果
    print(f"\n{'='*40}")
    print(f"  图片: {image_path}")
    print(f"  预测: {pred}")
    print(f"  置信度: {conf*100:.1f}%")
    print(f"{'='*40}\n")
    print("各类别概率:")
    for d, p in enumerate(probs[0].cpu().tolist()):
        bar = "█" * int(p * 40)
        marker = " ←" if d == pred else ""
        print(f"  {d}: {bar} {p:.3f}{marker}")

    # 显示图片
    plt.figure(figsize=(4, 4))
    display_img = img_tensor.cpu().squeeze()
    plt.imshow(display_img, cmap="gray")
    color = "green" if conf > 0.9 else "orange" if conf > 0.7 else "red"
    plt.title(f"Prediction: {pred}  ({conf*100:.1f}%)", fontsize=16,
             fontweight="bold", color=color)
    plt.axis("off")
    plt.tight_layout()
    path = os.path.join(SCRIPT_DIR, "prediction_result.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"\n预测结果已保存至 {path}")

    return pred


# ==================== 6. 数据预览 ====================
def preview_data():
    """随机显示一批 MNIST 图片，确认数据加载正确"""
    train_loader, _ = get_data_loaders(batch_size=64)
    images, labels = next(iter(train_loader))

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(images[i].squeeze(), cmap="gray")
        ax.set_title(f"Label: {labels[i].item()}", fontsize=14)
        ax.axis("off")

    plt.suptitle("MNIST Data Preview", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(SCRIPT_DIR, "mnist_preview.png")
    plt.savefig(path, dpi=150)
    plt.show()
    print(f"数据预览已保存至 {path}")


# ==================== 7. 交互式手写测试 ====================
def interactive_draw_and_predict(model_path=None):
    """
    用 matplotlib 做画布，按住鼠标左键写数字，松开自动识别。
    """
    if model_path is None:
        model_path = MODEL_PATH

    import matplotlib
    matplotlib.use("TkAgg")

    if not os.path.exists(model_path):
        print(f"模型文件 '{model_path}' 不存在。请先训练: python mnist_cnn.py")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model = MNIST_CNN(num_classes=10).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 白底 280×280
    canvas = np.full((280, 280), 255, dtype=np.uint8)
    drawing = False
    last_x, last_y = 0, 0

    plt.ion()  # 交互模式——允许实时更新
    fig, ax = plt.subplots(figsize=(5, 5))
    img_handle = ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])

    status_text = ax.set_title("Hold mouse & draw. Release to predict.", fontsize=14)

    def redraw():
        """更新图像数据并强制刷新 GUI"""
        img_handle.set_data(canvas)
        plt.pause(0.0001)  # 极短暂停，让 GUI 处理重绘事件

    def paint_at(cx, cy):
        """在 canvas 上 (cx,cy) 处画半径 9 的黑色圆"""
        r = 9
        y0 = max(0, cy - r)
        y1 = min(280, cy + r + 1)
        x0 = max(0, cx - r)
        x1 = min(280, cx + r + 1)
        rsq = r * r
        for y in range(y0, y1):
            dy2 = (y - cy) ** 2
            for x in range(x0, x1):
                if (x - cx) ** 2 + dy2 <= rsq:
                    canvas[y, x] = 0

    def on_press(event):
        nonlocal drawing, last_x, last_y
        if event.inaxes != ax:
            return
        drawing = True
        last_x, last_y = int(event.xdata), int(event.ydata)
        paint_at(last_x, last_y)
        redraw()

    def on_motion(event):
        nonlocal last_x, last_y
        if not drawing or event.inaxes != ax:
            return
        x1, y1 = int(event.xdata), int(event.ydata)
        # 在上一位置和当前位置之间插值画线
        import math
        dist = math.hypot(x1 - last_x, y1 - last_y)
        steps = max(1, int(dist / 2))
        for i in range(steps + 1):
            t = i / steps
            paint_at(int(last_x + (x1 - last_x) * t),
                     int(last_y + (y1 - last_y) * t))
        last_x, last_y = x1, y1
        redraw()

    def on_release(event):
        nonlocal drawing
        if not drawing:
            return
        drawing = False
        # 识别
        img = Image.fromarray(255 - canvas).resize((28, 28), Image.Resampling.LANCZOS)
        t = transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize((0.1307,), (0.3081,))])
        tensor = t(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)
            conf, pred = probs.max(1)
            p, c = pred.item(), conf.item()

        color = "green" if c > 0.9 else "orange" if c > 0.7 else "red"
        status_text.set_text(f"Pred: {p}  (confidence: {c*100:.1f}%)")
        status_text.set_color(color)
        plt.pause(0.0001)

        print(f"\n  预测: {p}  置信度: {c*100:.1f}%")
        for d, prob in enumerate(probs[0].cpu().tolist()):
            print(f"  {d}: {'█'*int(prob*40)} {prob:.3f}{' ←' if d==p else ''}")

    def on_key(event):
        nonlocal canvas
        if event.key == "c":
            canvas.fill(255)
            redraw()
            status_text.set_text("Cleared. Draw again.")
            status_text.set_color("black")
            plt.pause(0.0001)
            print("画布已清除")
        elif event.key == "q":
            plt.close("all")

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("key_press_event", on_key)

    plt.tight_layout()
    print("🖊 画布已打开 — 按住鼠标左键在白色区域写字，松开自动识别")
    print("   C = 清除 | Q = 退出")
    plt.show(block=True)  # block=True 保持窗口打开直到手动关闭


# ==================== 8. 主函数 ====================
def main():
    parser = argparse.ArgumentParser(
        description="MNIST CNN 手写数字识别",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python mnist_cnn.py                          # 训练 + 评估
  python mnist_cnn.py --train --epochs 10      # 训练 10 轮
  python mnist_cnn.py --predict my_digit.png   # 预测手写图片
  python mnist_cnn.py --analyze                # 查看错误样本
  python mnist_cnn.py --preview                # 预览数据集
        """
    )
    parser.add_argument("--train",    action="store_true",  help="训练模型")
    parser.add_argument("--predict",  type=str, default=None, help="预测指定图片")
    parser.add_argument("--analyze",  action="store_true",  help="分析模型错误样本")
    parser.add_argument("--draw",     action="store_true",  help="打开画布手写测试 (需要 tkinter)")
    parser.add_argument("--preview",  action="store_true",  help="预览 MNIST 数据集")
    parser.add_argument("--epochs",   type=int, default=5,   help="训练轮数 (默认: 5)")
    parser.add_argument("--batch-size", type=int, default=64, help="批次大小 (默认: 64)")
    parser.add_argument("--lr",       type=float, default=0.001, help="学习率 (默认: 0.001)")
    parser.add_argument("--model", type=str, default=None, help=f"模型文件路径 (默认: {MODEL_PATH})")
    args = parser.parse_args()

    # 判断是否显式指定了某个模式
    explicit_action = args.predict or args.analyze or args.preview or args.train

    if args.preview:
        preview_data()
        return

    if args.predict:
        predict_image(args.predict, args.model)
        return

    if args.analyze:
        analyze_errors(args.model)
        return

    if args.draw:
        interactive_draw_and_predict(args.model)
        return

    # 默认行为：训练
    train(model_path=args.model, epochs=args.epochs,
          batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
