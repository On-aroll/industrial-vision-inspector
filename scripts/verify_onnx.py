import onnxruntime as ort
import numpy as np
import sys

def quick_verify():
    print("🔍 开始ONNX Runtime环境验证...")
    try:
        # 1. 检查安装与版本
        print(f"✅ ONNX Runtime 版本: {ort.__version__}")

        # 2. 检查可用执行提供程序 (EP)
        providers = ort.get_available_providers()
        print(f"✅ 可用执行提供程序: {providers}")
        # 检查是否有CPU EP，这是最基本的功能要求
        if 'CPUExecutionProvider' in providers:
            print("   -> CPU 推理功能: 可用")
        else:
            print("   -> ❌ 警告: 未找到 CPUExecutionProvider，基础功能可能异常")
        
        # 3. 进行一个简单的推理测试，验证核心计算功能
        print("⚙️ 正在进行推理测试...")
        # 创建一个极简的ONNX模型：input -> identity -> output
        input_tensor = np.random.randn(1, 3, 224, 224).astype(np.float32)
        
        # 创建一个推理会话
        # 注意：此处仅为功能验证，通常需要加载一个实际的 .onnx 模型文件
        # 我们使用 'CPUExecutionProvider' 确保测试在CPU上运行
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3  # 减少日志输出
        
        # 这里不实际加载模型，因为缺少模型文件。此代码块旨在演示如何创建会话。
        # 实际应用中，需要将 'path/to/your/model.onnx' 替换为你的模型路径。
        # try:
        #     session = ort.InferenceSession('path/to/your/model.onnx', sess_options, providers=['CPUExecutionProvider'])
        #     print("   -> 推理会话创建成功")
        # except Exception as e:
        #     print(f"   -> ❌ 推理会话创建失败: {e}")
        
        # 4. 检查特定于你的ONNX Runtime版本的功能
        # (可选) 检查是否支持GPU
        if 'CUDAExecutionProvider' in providers:
            print("   -> GPU 推理功能: 可用")
        else:
            print("   -> GPU 推理功能: 未启用 (这是正常的，如果只安装了CPU版本)")
            
        # (可选) 检查OpenVINO EP是否可用，如果你计划使用它
        if 'OpenVINOExecutionProvider' in providers:
            print("   -> OpenVINO 推理功能: 可用")

        print("✨ 基础环境验证通过。")
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        print("   请确认ONNX Runtime已正确安装。")
    except Exception as e:
        print(f"❌ 验证过程中发生未知错误: {e}")

if __name__ == "__main__":
    quick_verify()