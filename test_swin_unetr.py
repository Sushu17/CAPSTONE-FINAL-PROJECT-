import torch
from monai.networks.nets import SwinUNETR

print("=" * 60)
print("3D SWIN UNETR ARCHITECTURE TEST")
print("=" * 60)

print("PyTorch version:", torch.__version__)

model = SwinUNETR(
    in_channels=1,
    out_channels=5,
    feature_size=24,
    use_checkpoint=False,
    spatial_dims=3  
)

print("\nModel created successfully!")

x = torch.randn(1, 1, 96, 96, 96)

print("Input shape :", x.shape)

with torch.no_grad():
    y = model(x)

print("Output shape:", y.shape)

print("\nExpected input : torch.Size([1, 1, 96, 96, 96])")
print("Expected output: torch.Size([1, 5, 96, 96, 96])")

if tuple(y.shape) == (1, 5, 96, 96, 96):
    print("\n✅ 3D SWIN UNETR TEST PASSED")
    print("Architecture is ready for training.")
else:
    print("\n❌ OUTPUT SHAPE MISMATCH")

print("=" * 60)