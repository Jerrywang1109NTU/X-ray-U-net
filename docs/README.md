# UNet图像分割项目

基于PyTorch实现的UNet图像分割模型，用于训练和预测图像分割mask。

## 项目结构

```
.
├── data/                      # 数据集目录
│   ├── images/               # 原始图像
│   ├── masks/                # 标注mask
│   ├── train.txt             # 训练集ID列表
│   ├── val.txt               # 验证集ID列表
│   └── test.txt              # 测试集ID列表
├── model.py                  # UNet模型定义
├── dataset.py                # 数据加载和预处理
├── train.py                  # 训练脚本
├── predict.py                # 预测脚本
└── requirements.txt          # 依赖包
```

## 环境配置

### 安装依赖

```bash
pip install -r requirements.txt
```

### 依赖包说明

- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- Pillow >= 9.0.0
- numpy >= 1.21.0
- matplotlib >= 3.5.0
- tqdm >= 4.64.0
- tensorboard >= 2.10.0

## 数据集

数据集包含44张图像：
- 训练集: 25张
- 验证集: 5张  
- 测试集: 14张

每张图像都有对应的mask标注。

## 模型训练

### 基本训练

```bash
python train.py
```

### 自定义参数训练

```bash
python train.py --epochs 100 --batch_size 4 --lr 1e-4 --img_size 256
```

### 训练参数说明

- `--data_dir`: 数据目录路径 (默认: `data`)
- `--img_size`: 图像尺寸 (默认: `256`)
- `--epochs`: 训练轮数 (默认: `100`)
- `--batch_size`: 批次大小 (默认: `4`)
- `--lr`: 学习率 (默认: `1e-4`)
- `--bilinear`: 使用双线性插值上采样
- `--num_workers`: 数据加载线程数 (默认: `0`)
- `--save_interval`: 保存检查点间隔 (默认: `10`)

### 训练输出

训练过程中会保存：
- `checkpoints/[timestamp]/`: 模型检查点目录
  - `best_loss.pth`: 验证集loss最低的模型
  - `best_dice.pth`: 验证集dice最高的模型
  - `checkpoint_epoch_N.pth`: 定期保存的检查点
  - `final.pth`: 最终模型
- `runs/[timestamp]/`: TensorBoard日志

### 查看训练过程

使用TensorBoard查看训练曲线：

```bash
tensorboard --logdir=runs
```

## 模型预测

### 1. 批量预测图像

对单张图像或整个目录的图像进行预测：

```bash
# 预测单张图像
python predict.py --checkpoint checkpoints/xxx/best_dice.pth --input path/to/image.png --visualize

# 预测整个目录
python predict.py --checkpoint checkpoints/xxx/best_dice.pth --input path/to/images/ --visualize
```

### 2. 测试集评估

在测试集上评估模型性能：

```bash
python predict.py --checkpoint checkpoints/xxx/best_dice.pth --test_mode --visualize
```

### 预测参数说明

- `--checkpoint`: 模型检查点路径 (必需)
- `--input`: 输入图像或目录路径 (批量预测模式必需)
- `--output_dir`: 输出目录 (默认: `predictions`)
- `--img_size`: 图像尺寸 (默认: `256`)
- `--threshold`: 二值化阈值 (默认: `0.5`)
- `--visualize`: 生成可视化结果
- `--test_mode`: 在测试集上评估
- `--data_dir`: 数据目录 (测试模式使用, 默认: `data`)

### 预测输出

批量预测模式：
- `predictions/masks/`: 预测的mask图像
- `predictions/visualizations/`: 可视化结果 (如果使用 `--visualize`)

测试集评估模式：
- `predictions/test_predictions/`: 测试集预测结果和对比图
- 控制台打印评估指标 (平均IoU, Dice等)

## 模型架构

使用经典的UNet架构：
- 编码器: 4层下采样 (64 -> 128 -> 256 -> 512 -> 1024)
- 解码器: 4层上采样，带跳跃连接
- 输出: 单通道分割mask

模型参数量约31M。

## 损失函数

使用组合损失函数:
- BCE Loss (Binary Cross Entropy)
- Dice Loss

组合权重: 0.5 * BCE + 0.5 * Dice

## 评估指标

- **IoU** (Intersection over Union): 交并比
- **Dice Coefficient**: Dice系数
- **Accuracy**: 像素准确率

## 数据增强

训练时使用的数据增强：
- 随机水平翻转
- 随机垂直翻转
- 随机90度旋转

## 示例工作流程

### 完整训练和预测流程

```bash
# 1. 训练模型
python train.py --epochs 100 --batch_size 4 --lr 1e-4

# 2. 查看训练过程 (另开终端)
tensorboard --logdir=runs

# 3. 在测试集上评估
python predict.py --checkpoint checkpoints/20241103_120000/best_dice.pth --test_mode --visualize

# 4. 预测新图像
python predict.py --checkpoint checkpoints/20241103_120000/best_dice.pth --input new_images/ --visualize
```

## 注意事项

1. **GPU加速**: 如果有GPU，代码会自动使用CUDA加速
2. **内存使用**: 如果显存不足，可以减小 `batch_size` 或 `img_size`
3. **数据加载**: Windows下建议设置 `--num_workers 0`
4. **可视化**: 使用 `--visualize` 会生成详细的可视化结果，但会增加预测时间

## 性能优化建议

1. **增加训练数据**: 44张图像相对较少，可以考虑更多数据增强
2. **调整学习率**: 使用学习率调度器，模型会自动调整
3. **尝试不同损失权重**: 修改 `train.py` 中的 `CombinedLoss(bce_weight=0.5)`
4. **模型ensemble**: 使用多个检查点进行集成预测

## 常见问题

**Q: 训练时显存不足怎么办？**  
A: 减小 `--batch_size` 或 `--img_size`

**Q: 如何选择最佳模型？**  
A: 通常选择 `best_dice.pth`，Dice系数对分割任务更重要

**Q: 预测结果不理想怎么办？**  
A: 尝试调整 `--threshold` 参数，或增加训练轮数

**Q: 如何在自己的数据集上使用？**  
A: 按照 `data/` 目录结构组织数据，创建对应的train/val/test.txt文件

## License

MIT License

