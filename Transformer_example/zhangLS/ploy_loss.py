import json
import os
import matplotlib.pyplot as plt


def draw_loss_curve(json_file='loss_history.json'):
    # 1. 读取保存的 JSON 数据
    try:
        with open(json_file, 'r') as f:
            history = json.load(f)
    except FileNotFoundError:
        print(f"找不到文件 {json_file}，请先运行 model.py 训练模型并生成数据。")
        return

    iters = history['iter']
    train_loss = history['train_loss']
    val_loss = history['val_loss']

    # 2. 设置图表样式 (设置中文字体，防止中文乱码)
    plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 用黑体，Mac 可以换成 'Arial Unicode MS'
    plt.rcParams['axes.unicode_minus'] = False

    # 3. 创建画布，设置大小
    plt.figure(figsize=(10, 6), dpi=100)

    # 4. 绘制两条折线
    # 训练集用蓝色，实线，带圆点
    plt.plot(iters, train_loss, label='训练集 Loss (Train)', color='#1f77b4', marker='o', linestyle='-', linewidth=2)
    # 验证集用红色，虚线，带方块
    plt.plot(iters, val_loss, label='验证集 Loss (Validation)', color='#d62728', marker='s', linestyle='--',
             linewidth=2)

    # 5. 添加图表元素
    plt.title('MiniGPT 训练损失曲线', fontsize=16, fontweight='bold')
    plt.xlabel('训练步数 (Iterations)', fontsize=12)
    plt.ylabel('损失值 (Loss)', fontsize=12)
    plt.legend(fontsize=12, loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.6)  # 添加网格线，增加易读性

    # 6. 保存图片到本地
    save_dir = 'show'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'loss.png')
    plt.savefig(save_path, bbox_inches='tight')
    print(f"曲线图已成功保存至: {save_path}")

    # 7. 弹窗显示
    plt.show()


if __name__ == '__main__':
    draw_loss_curve()