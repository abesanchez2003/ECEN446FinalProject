import torch
import numpy as np

def run_inference_torch(model, X_np: np.ndarray):
    """
    X_np: numpy array of shape (batch, N_code), dtype float32
    Returns: numpy array of same shape with model output
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    with torch.no_grad():
        X = torch.from_numpy(X_np.astype(np.float32)).to(device)
        Yhat = model(X).cpu().numpy()
    return Yhat