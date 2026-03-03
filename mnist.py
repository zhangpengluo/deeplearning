import numpy as np
import struct
import os
import urllib.request
import gzip


def download_mnist(path='./mnist_data'):
    """下载MNIST数据集（使用可用镜像）"""
    os.makedirs(path, exist_ok=True)
    base_url = 'https://ossci-datasets.s3.amazonaws.com/mnist/'

    files = [
        'train-images-idx3-ubyte.gz',
        'train-labels-idx1-ubyte.gz',
        't10k-images-idx3-ubyte.gz',
        't10k-labels-idx1-ubyte.gz'
    ]
    for f in files:
        filepath = os.path.join(path, f)
        if not os.path.exists(filepath):
            print(f'正在下载 {f} ...')
            urllib.request.urlretrieve(base_url + f, filepath)
            print(f'{f} 下载完成')
        else:
            print(f'{f} 已存在，跳过下载')


def load_images(filepath):
    """加载MNIST图像文件"""
    with gzip.open(filepath, 'rb') as f:
        # 读取文件头：魔数、图片数量、行数、列数
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        # 读取像素数据
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num, rows * cols)  # 展平为 784 维向量
    return images


def load_labels(filepath):
    """加载MNIST标签文件"""
    with gzip.open(filepath, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


def load_mnist(path='./mnist_data'):
    """加载完整的MNIST数据集"""
    download_mnist(path)

    X_train = load_images(os.path.join(path, 'train-images-idx3-ubyte.gz'))
    y_train = load_labels(os.path.join(path, 'train-labels-idx1-ubyte.gz'))
    X_test = load_images(os.path.join(path, 't10k-images-idx3-ubyte.gz'))
    y_test = load_labels(os.path.join(path, 't10k-labels-idx1-ubyte.gz'))

    return X_train, y_train, X_test, y_test
class ANN:
    def __init__(self, input_size=784, hidden_size=128, output_size=10):
        """
        初始化网络参数
        使用 He 初始化（适合 ReLU 激活函数）
        """
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def relu(self, z):
        """ReLU激活函数: max(0, z)"""
        return np.maximum(0, z)

    def relu_derivative(self, z):
        """ReLU的导数: z>0 时为1，否则为0"""
        return (z > 0).astype(float)

    def softmax(self, z):
        """
        Softmax函数: 将输出转化为概率分布
        减去最大值防止数值溢出
        """
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def one_hot(self, labels, num_classes=10):
        """
        将标签转为 one-hot 编码
        例如: 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
        """
        m = labels.shape[0]
        one_hot_matrix = np.zeros((m, num_classes))
        one_hot_matrix[np.arange(m), labels] = 1
        return one_hot_matrix

    def forward(self, X):
        """
        前向传播过程

        X (m, 784) → z1 (m, 128) → a1 (m, 128) → z2 (m, 10) → a2 (m, 10)
        """
        self.z1 = X @ self.W1 + self.b1  # 线性变换1
        self.a1 = self.relu(self.z1)  # ReLU 激活
        self.z2 = self.a1 @ self.W2 + self.b2  # 线性变换2
        self.a2 = self.softmax(self.z2)  # Softmax 输出概率
        return self.a2

    def compute_loss(self, y_pred, y_true_onehot):
        """
        交叉熵损失函数
        L = -1/m * Σ Σ y_true * log(y_pred)
        """
        m = y_true_onehot.shape[0]
        # 裁剪防止 log(0)
        y_pred_clipped = np.clip(y_pred, 1e-12, 1 - 1e-12)
        loss = -np.sum(y_true_onehot * np.log(y_pred_clipped)) / m
        return loss

    def backward(self, X, y_true_onehot, learning_rate=0.01):
        """
        反向传播 + 参数更新

        核心公式推导:
        dL/dz2 = a2 - y_true              (softmax + 交叉熵的简洁梯度)
        dL/dW2 = a1^T · dz2
        dL/db2 = sum(dz2)
        dL/da1 = dz2 · W2^T
        dL/dz1 = dL/da1 * ReLU'(z1)
        dL/dW1 = X^T · dz1
        dL/db1 = sum(dz1)
        """
        m = X.shape[0]  # 样本数量

        # === 输出层梯度 ===
        dz2 = self.a2 - y_true_onehot  # (m, 10)
        dW2 = (self.a1.T @ dz2) / m  # (128, 10)
        db2 = np.sum(dz2, axis=0, keepdims=True) / m  # (1, 10)

        # === 隐藏层梯度 ===
        da1 = dz2 @ self.W2.T  # (m, 128)
        dz1 = da1 * self.relu_derivative(self.z1)  # (m, 128)
        dW1 = (X.T @ dz1) / m  # (784, 128)
        db1 = np.sum(dz1, axis=0, keepdims=True) / m  # (1, 128)

        # === 梯度下降更新参数 ===
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def predict(self, X):
        """预测类别（取概率最大的类）"""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X, y_true):
        """计算预测准确率"""
        predictions = self.predict(X)
        return np.mean(predictions == y_true)

    def train(self, X_train, y_train, X_test, y_test,
              epochs=30, batch_size=64, learning_rate=0.1):
        """
        Mini-Batch 梯度下降训练

        参数:
            epochs: 训练轮数
            batch_size: 每批样本数
            learning_rate: 学习率
        """
        m = X_train.shape[0]
        y_train_onehot = self.one_hot(y_train)

        for epoch in range(epochs):
            # 打乱数据顺序
            indices = np.random.permutation(m)
            X_shuffled = X_train[indices]
            y_shuffled = y_train_onehot[indices]

            # Mini-Batch 训练
            total_loss = 0
            num_batches = 0

            for i in range(0, m, batch_size):
                X_batch = X_shuffled[i:i + batch_size]
                y_batch = y_shuffled[i:i + batch_size]

                # 前向传播
                y_pred = self.forward(X_batch)

                # 计算损失
                total_loss += self.compute_loss(y_pred, y_batch)
                num_batches += 1

                # 反向传播 + 更新参数
                self.backward(X_batch, y_batch, learning_rate)

            # 每个 epoch 打印信息
            avg_loss = total_loss / num_batches
            train_acc = self.accuracy(X_train, y_train)
            test_acc = self.accuracy(X_test, y_test)

            print(f'Epoch {epoch + 1:3d}/{epochs} | '
                  f'Loss: {avg_loss:.4f} | '
                  f'训练准确率: {train_acc:.4f} | '
                  f'测试准确率: {test_acc:.4f}')


if __name__ == '__main__':
    # 1. 加载数据
    print('=' * 60)
    print('正在加载 MNIST 数据集...')
    print('=' * 60)
    X_train, y_train, X_test, y_test = load_mnist()

    print(f'训练集: {X_train.shape[0]} 张图片')
    print(f'测试集: {X_test.shape[0]} 张图片')
    print(f'图片维度: {X_train.shape[1]} (28×28 展平)')

    # 2. 数据预处理：归一化到 [0, 1]
    X_train = X_train.astype(np.float64) / 255.0
    X_test = X_test.astype(np.float64) / 255.0

    # 3. 创建并训练神经网络
    print('\n' + '=' * 60)
    print('开始训练神经网络')
    print('网络结构: 784 → 128 (ReLU) → 10 (Softmax)')
    print('=' * 60 + '\n')

    nn = ANN(input_size=784, hidden_size=128, output_size=10)
    nn.train(X_train, y_train, X_test, y_test,
             epochs=30,
             batch_size=64,
             learning_rate=0.1)

print('\n' + '=' * 60)
final_acc = nn.accuracy(X_test, y_test)
print(f'🎯 最终测试准确率: {final_acc:.4f} ({final_acc * 100:.2f}%)')
print('=' * 60)

# 5. 展示几个预测示例
print('\n预测示例:')
sample_indices = np.random.choice(len(X_test), 10, replace=False)
predictions = nn.predict(X_test[sample_indices])
true_labels = y_test[sample_indices]

for i, (pred, true) in enumerate(zip(predictions, true_labels)):
    status = '✓' if pred == true else '✗'
    print(f'  样本{i + 1}: 预测={pred}, 真实={true}  {status}')