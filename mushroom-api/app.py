from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from PIL import Image
from torchvision import transforms
import os
import warnings

warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# 跳过 ngrok / 云端拦截提示
@app.after_request
def add_header(response):
    response.headers['ngrok-skip-browser-warning'] = 'true'
    response.headers['User-Agent'] = 'Mozilla/5.0'
    return response

# ===================== 设备与路径配置 =====================
DEVICE = torch.device("cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ===================== 加载模型（PythonAnywhere 100% 兼容） =====================
try:
    model_path = os.path.join(BASE_DIR, "mushroom_model.pth")
    class_path = os.path.join(BASE_DIR, "mushroom_classes.pth")
    toxicity_path = os.path.join(BASE_DIR, "mushroom_toxicity.pth")

    model = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.eval()
    class_names = torch.load(class_path)
    toxicity_map = torch.load(toxicity_path)
except Exception as e:
    print(f"[ERROR] 模型加载失败: {e}")

# ===================== 图片预处理 =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ===================== 读取蘑菇描述 =====================
def get_mushroom_desc(name, toxicity):
    try:
        txt_path = os.path.join(BASE_DIR, "mushroom_data", toxicity, name, f"{name}.txt")
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                return f.read().strip()
    except:
        return "描述读取失败"
    return "暂无描述"

# ===================== 识别接口（小程序云函数专用） =====================
@app.route('/recognize', methods=['POST'])
def recognize():
    try:
        if 'image' not in request.files:
            return jsonify({"code": 400, "error": "未上传图片"})

        file = request.files['image']
        if file.filename == '':
            return jsonify({"code": 400, "error": "未选择文件"})

        # 图片处理
        image = Image.open(file).convert("RGB")
        img_tensor = transform(image).unsqueeze(0).to(DEVICE)

        # 推理
        with torch.no_grad():
            outputs = model(img_tensor)
            conf = torch.softmax(outputs, dim=1)[0]
            max_conf, pred = torch.max(conf, 0)

            name = class_names[pred.item()]
            toxicity = toxicity_map.get(name, "未知")
            confidence = round(max_conf.item() * 100, 2)

        desc = get_mushroom_desc(name, toxicity)

        return jsonify({
            "code": 200,
            "name": name,
            "toxicity": toxicity,
            "confidence": confidence,
            "desc": desc
        })

    except Exception as e:
        return jsonify({"code": 500, "error": str(e)})

# ===================== 健康检查 =====================
@app.route('/health')
def health():
    return jsonify({
        "status": "ok",
        "msg": "PythonAnywhere 蘑菇识别API运行正常"
    })

# ===================== PythonAnywhere 不需要 app.run =====================
# if __name__ == '__main__':
#     app.run()