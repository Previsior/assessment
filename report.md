# 摘要
本项目用 CIFAR-10 做了两条生成模型路线的对比实验:
第一条是基于 DDPM 的 UNet diffusion, 从高斯噪声逐步去噪生成 32×32 彩色图像; 第二条是 iGPT 风格的离散自回归生成, 先训练一个适配 CIFAR-10 的 f4 VQGAN 把图像量化成 8×8 的离散 token (64 个 token / 图), 再用带 KV-cache 的 causal Transformer 按光栅顺序预测 token 序列并通过 VQGAN 解码回图像.
训练过程中记录训练 / 测试损失, 保存 checkpoint, 并提供统一的 eval 脚本批量生成样本用于 FID / KID 等指标评估.

# 项目架构
```text
.
├── utils/
│   ├── cifar10.py          # CIFAR-10 dataloader & normalization
│   ├── diffusion.py        # UNet + DDPM schedule / sampling / loss
│   └── igpt.py             # iGPT transformer + KV-cache + VQ helpers
├── configs/                # configuration file for cifar10 vqgan
├── sh/                     # bash command scripts
├── train_diffusion.py      # diffusion training scripts
├── train_igpt.py           # iGPT training scripts
├── main.py                 # vqgan training scripts
├── eval.py                 # sampling
└── taming/                 # VQGAN from https://github.com/CompVis/taming-transformers 
```

# 建模原理
## DDPM
DDPM 的核心思想是: 先定义一个固定的“前向加噪过程”把真实数据逐步扰动成接近标准高斯噪声; 再训练一个神经网络学习反向去噪过程, 从噪声逐步还原生成数据.
生成时只需要从高斯噪声开始, 沿反向链一步步采样即可得到样本.

### 1. 前向扩散过程 (Forward / Diffusion)
给定真实样本 $x_0 \sim q(x_0)$, 定义一个马尔可夫链逐步加噪:
$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\right), \quad t=1,\dots,T.
$$
其中 $\beta_t \in (0,1)$ 是预先设定的噪声强度 (noise schedule), 并记
$$
\alpha_t = 1-\beta_t,\quad \bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s.
$$
这个过程可以被“闭式”写成从 $x_0$ 直接采样 $x_t$:
$$
q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}\,x_0,\,(1-\bar{\alpha}_t)I\right),
$$
因此可以用一次噪声采样构造训练数据:
$$
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon,\quad \epsilon\sim\mathcal{N}(0,I).
$$
当 $T$ 足够大并且 $\beta_t$ 设计合适时，$x_T$ 会接近标准高斯:
$$
q(x_T) \approx \mathcal{N}(0,I).
$$

### 2. 反向生成过程 (Reverse / Denoising)
生成过程是学习一个反向马尔可夫链:
$$
p_\theta(x_{t-1}\mid x_t)=\mathcal{N}\!\left(\mu_\theta(x_t,t),\,\Sigma_\theta(x_t,t)\right),
\quad t=T,\dots,1,
$$
并配合先验 $p(x_T)=\mathcal{N}(0,I)$, 得到完整生成模型:
$$
p_\theta(x_{0:T}) = p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t).
$$
在 DDPM 的常见设定中, 方差 $\Sigma_\theta$ 往往固定为某个已知形式 (例如使用真实后验方差或其变体), 主要让网络学习均值项.

### 3. 用预测噪声参数化 ($\epsilon$-parameterization)
利用前向闭式形式, 我们可以从 $x_t$ 预测 $x_0$:
$$
\hat{x}_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\hat{\epsilon}_\theta(x_t,t)}{\sqrt{\bar{\alpha}_t}}.
$$
因此 DDPM 通常训练网络直接预测噪声 $\epsilon$:
$$
\hat{\epsilon}_\theta = \hat{\epsilon}_\theta(x_t,t).
$$
当使用简化目标时, 训练等价于对随机时间步 $t$ 的噪声回归:
$$
\mathcal{L}_{\text{simple}}(\theta)=
\mathbb{E}_{t,x_0,\epsilon}\left[\left\|\epsilon-\hat{\epsilon}_\theta(x_t,t)\right\|_2^2\right],
\quad x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon.
$$

### 4. 采样
生成时从 $x_T\sim\mathcal{N}(0,I)$ 开始, 按 $t=T\to 1$ 迭代采样:
1. 用网络得到 $\hat{\epsilon}_\theta(x_t,t)$;
2. 计算 $\hat{x}_0$ (可选将 $\hat{x}_0$ clip 到 $[-1,1]$ 提升稳定性);
3. 由设定的高斯分布采样得到 $x_{t-1}$.

最终得到 $x_0$ 作为生成图像样本.

## AR
自回归 (autoregressive, AR) 生成模型的核心思想是将高维对象表示为一个序列, 然后按顺序逐个预测下一个元素. 对于图像, iGPT 将图像展开为像素序列或离散 token 序列, 并使用 causal Transformer 按光栅顺序进行建模与生成.

### 1. 序列化表示
给定一张图像 $x$, 将其表示为长度为 $N$ 的序列 $x_{1:N} = (x_1, x_2, \dots, x_N)$. 在离散化版本中, 我们先用 VQGAN 等量化器将图像映射为离散 codebook 索引序列 $z_{1:N}$, 其中每个 $z_i \in \{0, 1, \dots, K-1\}$.

为了便于生成, 常在序列开头加入一个起始符号 BOS, 记为 $z_0$.

### 2. 自回归分解
AR 模型对序列的联合分布进行链式分解:
$$
p_\theta(z_{1:N}) = \prod_{i=1}^{N} p_\theta(z_i \mid z_{<i}),
$$
其中 $z_{<i} = (z_0, z_1, \dots, z_{i-1})$ 表示当前位置之前的所有 token. 这意味着模型在每一步只依赖过去信息, 通过 causal mask 保证不访问未来 token.

### 3. Transformer 参数化
使用 Transformer 编码历史 token 得到隐藏表示 $h_i$, 并通过线性层得到 logits:
$$
\text{logits}_i = W h_i,
$$
再经 softmax 得到条件分布:
$$
p_\theta(z_i = k \mid z_{<i}) = \frac{\exp(\text{logits}_{i,k})}{\sum_{j=1}^{K}\exp(\text{logits}_{i,j})}.
$$
通常会进行权重绑定, 即输出矩阵 $W$ 与 token embedding 矩阵共享参数, 同时使用可学习的位置编码为序列提供位置信息.

### 4. 训练目标
训练时采用最大似然, 等价于最小化负对数似然 (NLL) 或交叉熵:
$$
\mathcal{L}(\theta) = -\sum_{i=1}^{N} \log p_\theta(z_i \mid z_{<i}).
$$
实现中常用 teacher forcing, 即将真实前缀 $z_{<i}$ 作为输入来预测 $z_i$.

### 5. 采样与生成
生成时从 BOS 开始, 逐步采样:
$$
z_i \sim p_\theta(\cdot \mid z_{<i}), \quad i=1,\dots,N.
$$
常用温度系数控制随机性:
$$
p_\theta(z_i \mid z_{<i}) = \text{softmax}\!\left(\frac{\text{logits}_i}{\tau}\right),
$$
并可结合 top-k 截断来提升样本质量. 当序列是 VQ token 时, 生成得到 $z_{1:N}$ 后再通过 VQGAN 解码器还原为图像.


# 模型架构
本项目实现了两条生成建模路线, 分别对应连续空间上的扩散模型, 以及离散 token 空间上的自回归模型. 两者都以 CIFAR-10 的 $32\times 32$ 彩色图像为目标, 但建模对象和生成方式不同.

## UNet-DDPM
扩散模型使用一个 U-Net 作为去噪网络 $\epsilon_\theta(x_t, t)$. 训练时, 将真实图像 $x_0$ 按预设噪声日程加入噪声得到 $x_t$, 并让网络预测加入的高斯噪声 $\epsilon$, 优化目标为
$$
\mathcal{L}_{\text{DDPM}} = \mathbb{E}\left[\left\|\epsilon - \epsilon_\theta(x_t, t)\right\|_2^2\right],
\quad x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon.
$$
网络结构采用 DDPM 风格的 U-Net, 由多尺度下采样与上采样路径组成, 中间通过 skip-connection 融合高分辨率细节. 每个分辨率阶段堆叠若干 ResidualBlock, 并用时间步嵌入 (timestep embedding) 将 $t$ 注入到残差块中, 使网络在不同噪声强度下共享参数并自适应去噪. 生成时从 $x_T\sim\mathcal{N}(0, I)$ 开始, 迭代采样得到 $x_0$.

### VQGAN + iGPT
自回归路线首先训练一个 VQGAN 用于离散化, 将图像编码为离散 codebook 索引网格. 对 CIFAR-10 采用 f4 下采样, 因此 $32\times 32$ 图像会被映射为 $8\times 8$ 的 token 网格, 共 $N=64$ 个 token, 记为 $z_{1:N}$, 且 $z_i\in\{0,\dots,K-1\}$. 随后使用 causal Transformer 按光栅顺序建模 token 序列的联合分布:
$$
p_\theta(z_{1:N})=\prod_{i=1}^{N}p_\theta(z_i\mid z_{<i}),
$$
训练目标为负对数似然 (交叉熵):
$$
\mathcal{L}_{\text{AR}}=-\sum_{i=1}^{N}\log p_\theta(z_i\mid z_{<i}).
$$
Transformer 采用可学习的位置编码, 并使用权重绑定使 token embedding 矩阵与输出投影矩阵共享参数. 推理时通过自回归逐 token 采样生成 $z_{1:N}$, 再用 VQGAN 解码器将 token 网格还原为图像. 为提升采样效率, 生成实现中加入 KV-cache, 使每一步只计算新增 token 的注意力并复用历史 key / value.


# 实验结果
对于具体的网络架构参数和训练参数等细节, 参考训练脚本文件.

## VQGAN 重建效果

|     | vs train    | vs val      |
| --- | ----------- | ----------- |
| FID | 6.83417     | 12.09012    |
| KID | 0.003415778 | 0.004662404 |

## 生成效果
所有实验为无条件生成.

|                | \#param | FID (vs train) | KID (vs train) | FID (vs val) | KID (vs val) | img / s    |
| -------------- | ------- | -------------- | -------------- | ------------ | ------------ | ---------- |
| Unet-Diffusion | 55M     | 23.56436       | 0.0172287      | 23.64811     | 0.01683520   | 7.14       |
| VQGAN + iGPT   | 49M     | 20.69356       | 0.01300301     | 24.53287     | 0.01280524   | 385.37     |

没有经过什么调试, 指标仍有很大提升空间.

## 生成图片
### Diffusion
![alt text](Diffusion.png)

### iGPT
![alt text](iGPT.png)

# 思考讨论

## 优劣分析
扩散模型 (UNet-DDPM) 的优点是生成质量通常有保障, 训练目标是连续噪声回归, 优化比较平滑, 不太容易出现过拟合的情况. 它对样本覆盖也更好一些, 模式坍塌相对少见.

缺点是采样慢, 需要从 $t=T$ 迭代到 0, 哪怕 CIFAR-10 也要跑很多步, 推理成本高: 如上表所示, 相比于 AR 模型, 其生成速度要慢很多. 另外模型往往偏大, 训练和采样都吃算力, 想要加速通常要引入 DDIM, distillation, fewer-step 之类额外技巧.

---
离散自回归 (VQGAN + iGPT) 的优点是建模非常直接, 最大似然训练对应明确的对数似然目标, 评估也天然有 NLL 这样的指标. 生成过程可控性强, 采样时可以用 temperature, top-k 等简单手段调节多样性与质量, 且 KV-cache 让推理在每步只做增量计算.

缺点是, 自回归必须逐 token 生成, 速度仍然是线性的. 另外一个更严重的缺点是, 它把连续图像空间压到离散 codebook, 会引入量化损失, 其生成质量上限受到 VQGAN 表示能力限制, 且训练容易过拟合或变得过于自信, 导致泛化差和采样不平稳. 实际效果依赖于 VQGAN 训练质量，两个模型的误差会叠加.

## 生成方式探讨
现如今的生成模型基本都遵从着 **自回归** 的思想.

Diffusion 模型在前向过程中逐步加噪, 并在反向过程中预测噪声, 每一步在整体上去除一些噪声.
离散方面, 建模更偏向于局部. 每一步预测一个或多个位置的 token 类别, 并在之后就将这个位置固定.

在现实世界的创作中, 人们往往会对当前作品做一个整体上的观察, 得到全局信息, 根据全局信息决定在哪里继续编辑, 如何编辑.

这样大致分成两个阶段, 一阶段建模整体, 二阶段建模局部. 两个阶段循环.
