# 项目变更日志 / Changelog

## [2024-11-03] 目录结构重构

### ✨ 新增

- 📂 **新目录结构**: 创建了统一的 `runs/` 目录
  - `runs/train/` - 存放训练checkpoint
  - `runs/pred/` - 存放预测结果  
  - `runs/logs/` - 存放TensorBoard日志
- 📚 **文档目录**: 创建 `docs/` 目录，统一管理所有文档
  - `docs/README.md` - 详细项目文档
  - `docs/MODEL_COMMANDS.md` - 模型命令参考
  - `docs/SCRIPTS_USAGE.md` - 脚本使用指南
  - `docs/PROJECT_STRUCTURE.md` - 项目结构说明
  - `docs/DIRECTORY_RESTRUCTURE.md` - 目录重构指南
- 📝 **根目录README**: 创建简化版README，指向docs/获取详细信息

### 🔧 修改

#### Python脚本路径更新
- `train_wire.py`
  - checkpoint保存: `checkpoints/` → `runs/train/`
  - TensorBoard日志: `runs/` → `runs/logs/`
- `train_multi_gpu.py`
  - checkpoint保存: `checkpoints/` → `runs/train/`
  - TensorBoard日志: `runs/` → `runs/logs/`
- `predict_wire.py`
  - 预测结果: `predictions_wire_*/` → `runs/pred/wire_*/`
  - 测试评估: `test_predictions/` → `runs/pred/wire_test_*/`
- `predict_multigpu.py`
  - 预测结果: `predictions_*/` → `runs/pred/multigpu_*/`
  - 测试评估: `predictions/test_eval_*/` → `runs/pred/multigpu_test_*/`

#### Shell脚本更新
- `predict_test.sh` 和 `predict_images.sh`
  - 添加向后兼容逻辑：优先查找 `runs/train/`，如果没有再查找 `checkpoints/`
  - 支持旧checkpoint位置

#### 文档移动
- 所有Markdown文档从根目录移至 `docs/` 目录

### 🗑️ 删除

- 删除冗余训练脚本: `train.py`, `train_optimized.py`
- 删除冗余预测脚本: `predict.py`
- 删除工具脚本: `verify_setup.py`, `test_multi_gpu.py`, `analyze_data.py`
- 删除冗余文档: 7个Markdown文件整合到docs/目录
- 删除临时目录: `outputs/`

### ✅ 向后兼容

- 保留 `checkpoints/` 目录及其所有内容
- 保留 `predictions/` 目录及其所有内容
- Shell脚本支持同时查找新旧位置
- 所有旧模型仍然可用

### 📊 目录结构对比

#### 之前
```
U-NET++/
├── checkpoints/          # 训练checkpoint
├── predictions/          # 预测结果
├── runs/                 # TensorBoard日志
├── README.md            # 文档
├── MODEL_COMMANDS.md    # 文档
└── ...                  # 更多文档和脚本
```

#### 现在
```
U-NET++/
├── runs/                # 所有运行结果 ⭐
│   ├── train/          # checkpoint
│   ├── pred/           # 预测结果
│   └── logs/           # TB日志
├── docs/                # 所有文档 ⭐
│   ├── README.md
│   ├── MODEL_COMMANDS.md
│   └── ...
├── checkpoints/         # 旧checkpoint（兼容）
├── predictions/         # 旧预测（兼容）
├── README.md           # 简化版
└── [脚本文件]
```

### 🎯 优势

1. **更清晰**: 相关文件统一管理
2. **更专业**: 符合深度学习项目规范
3. **更易管理**: 便于备份、清理和版本控制
4. **完全兼容**: 旧文件仍然可用

### 📝 验证

- ✅ 所有Python脚本语法检查通过
- ✅ Shell脚本向后兼容测试
- ✅ 文档路径更新完成
- ✅ 旧数据完整保留

---

## 文件统计

### 保留的核心文件 (15个)
- Python脚本: 7个
- Shell脚本: 3个  
- 文档: 5个 (docs/)
- 配置: 1个

### 目录结构
- `data/`: 44张图像 + 44张掩码
- `checkpoints/`: 2个旧模型（向后兼容）
- `predictions/`: 旧预测结果（向后兼容）
- `runs/train/`: 新训练checkpoint
- `runs/pred/`: 新预测结果
- `runs/logs/`: TensorBoard日志
- `docs/`: 5个文档

---

更多详细信息请查看 `docs/DIRECTORY_RESTRUCTURE.md`

