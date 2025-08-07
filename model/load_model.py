import os
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

def inspect_model(model_path):
    if not os.path.exists(model_path):
        print(f"❌ File không tồn tại: {model_path}")
        return

    print(f"📂 Đang load mô hình từ: {model_path}")
    model = load_model(model_path)

    print("\n📊 [1] Tổng quan mô hình:")
    model.summary()

    print("\n🧱 [2] Thông tin từng lớp:")
    for i, layer in enumerate(model.layers):
        print(f"\n--- Lớp {i+1} ---")
        print(f"Tên lớp     : {layer.name}")
        print(f"Loại lớp     : {layer.__class__.__name__}")
        try:
            print(f"Input shape  : {layer.input_shape}")
            print(f"Output shape : {layer.output_shape}")
        except AttributeError:
            print("Không có thông tin shape (lớp không có input rõ ràng)")
        print(f"Số tham số   : {layer.count_params()}")
        print(f"Trainable    : {layer.trainable}")

    print("\n⚙️ [3] Cấu hình huấn luyện (compile config):")
    try:
        print(f"Loss function : {model.loss}")
        print(f"Optimizer     : {type(model.optimizer).__name__}")
        print(f"Metrics       : {model.metrics_names}")
    except:
        print("Không có thông tin compile. Có thể mô hình chưa được compile trước khi lưu.")

    print("\n📐 [4] Input / Output tổng thể:")
    print(f"Input shape  : {model.input_shape}")
    print(f"Output shape : {model.output_shape}")

    print("\n🔢 [5] Tổng số tham số:")
    print(f"Tham số trainable   : {sum([layer.count_params() for layer in model.layers if layer.trainable])}")
    print(f"Tham số non-trainable : {sum([layer.count_params() for layer in model.layers if not layer.trainable])}")
    print(f"Tổng số tham số      : {model.count_params()}")

    print("\n🖼 [6] Vẽ sơ đồ mô hình (nếu có thư viện graphviz):")
    try:
        plot_model(model, to_file='model_architecture.png', show_shapes=True, show_layer_names=True)
        print("✅ Đã lưu sơ đồ mô hình vào: model_architecture.png")
    except Exception as e:
        print(f"⚠️ Không thể vẽ sơ đồ mô hình. Lý do: {e}")

if __name__ == '__main__':
    model_path = 'cnn8grps_rad1_model.h5'  # Đổi tên file tại đây nếu cần
    inspect_model(model_path)
