import torch
import tiktoken
# 从 model.py 中导入之前定义好的 MiniGPT 类和所有超参数
from model import MiniGPT, vocab_size, d_model, num_blocks, num_heads, context_length, device

# 1. 加载分词器
encoding = tiktoken.get_encoding("cl100k_base")

# 2. 实例化模型并加载权重
model = MiniGPT(vocab_size, d_model, num_blocks, num_heads, context_length, dropout=0.1)
model = model.to(device)

# 加载训练好的权重（注意替换为你保存的文件名）
checkpoint_path = 'models/gpt_latest.pth'
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])

# 切换到评估模式（关闭 dropout 等）
model.eval()
print(f"成功加载模型，训练步数：{checkpoint['iter']}，Val Loss：{checkpoint['loss']:.4f}")


# 3. 定义生成函数
@torch.no_grad()
def generate_text(prompt, max_new_tokens=100, temperature=0.8, top_k=50):
    """
    prompt: 输入的开头提示词
    max_new_tokens: 最多生成多少个新词
    temperature: 温度（越高越随机/创新，越低越保守/死板，建议 0.7-1.0）
    top_k: 每次只从概率最高的 k 个词里选，防止生成极其生僻的乱码
    """
    # 将输入文本转为 Token ID 并增加 Batch 维度
    idx = torch.tensor(encoding.encode(prompt), dtype=torch.long)[None, ...].to(device)

    for _ in range(max_new_tokens):
        # 关键：如果输入长度超过 context_length，必须截断前面多余的，否则位置编码会报错
        idx_cond = idx[:, -context_length:]

        # 前向传播，获取预测结果 (只需要 logits，不需要 targets)
        logits, _ = model(idx_cond)

        # 只拿最后一个时间步的预测结果（即预测下一个词的 logits）
        logits = logits[:, -1, :]

        # 应用温度缩放 (Temperature)
        logits = logits / temperature

        # 应用 top_k 过滤：把概率排在 k 名之外的词全部变成负无穷
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')

        # 将 logits 转换为概率分布
        probs = torch.softmax(logits, dim=-1)

        # 根据概率分布采样下一个词
        next_idx = torch.multinomial(probs, num_samples=1)

        # 将新生成的词拼接到已有序列后面
        idx = torch.cat((idx, next_idx), dim=1)

    # 将最终的 Token ID 序列解码回人类可读的文本
    generated_text = encoding.decode(idx[0].tolist())
    return generated_text


# 4. 运行测试
if __name__ == '__main__':
    print("\n--- 开始生成 ---")

    # 这里你可以换成任何你想让模型续写的开头
    prompt_text = "To increase sales, you must"
    print(f"输入: {prompt_text}\n")

    result = generate_text(
        prompt=prompt_text,
        max_new_tokens=100,  # 生成 100 个 token
        temperature=0.7,  # 温度设置低一点，让它别太乱
        top_k=40
    )

    print("模型续写:")
    print(result)
    print("\n----------------")