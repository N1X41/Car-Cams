import torch
import torchvision.models as models

model = models.efficientnet_b0(pretrained=True)
model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "effb0.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=12,
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"}
    }
)

print("Saved effb0.onnx")